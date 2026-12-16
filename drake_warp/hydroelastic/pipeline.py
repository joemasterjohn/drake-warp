"""`HydroelasticPipeline`: hydroelastic contact surfaces as Newton contacts.

Construction reads the model's shapes once: it builds each compliant
geometry (`geometry.py`), enumerates the candidate shape pairs under
Newton's collision filtering, and combines each pair's materials. Each
`collide` call culls the pairs, computes the contact surfaces on the device
(`kernels.py`), and appends one contact per face to a `newton.Contacts`
buffer that `SolverDrake.step` consumes like any other. Nothing reads back
to the host, so `collide` can be captured in a graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np
import warp as wp
from newton import CollisionPipeline, Contacts, GeoType, Model

from drake_warp._warp_internal import active_tape, use_tape
from drake_warp.hydroelastic.adjoint import contact_adjoint
from drake_warp.hydroelastic.geometry import (
    COMPLIANT_GEO_TYPES,
    CompliantGeometry,
    build_compliant_geometries,
    pack_geometries,
    read_shape_properties,
)
from drake_warp.hydroelastic.kernels import (
    MAX_POLYGON_VERTICES,
    PAIR_KIND_COMPLIANT,
    PAIR_KIND_HALF_SPACE,
    HydroelasticCandidates,
    HydroelasticContactOutput,
    HydroelasticPairData,
    hydroelastic_candidate_polygons,
    hydroelastic_cull_pairs,
    hydroelastic_find_candidates,
    hydroelastic_half_space_contacts,
    hydroelastic_surface_mesh,
)
from drake_warp.hydroelastic.rigid import RigidSurfaces
from drake_warp.params import require_finite_float32

wp.set_module_options({"enable_backward": False})

PAIR_KIND_RIGID_SURFACE = 2


def _contact_fields(contacts):
    return [
        contacts.rigid_contact_point0,
        contacts.rigid_contact_point1,
        contacts.rigid_contact_normal,
        contacts.rigid_contact_stiffness,
    ]


@dataclass(frozen=True, kw_only=True)
class HydroelasticConfig:
    """Settings of a `HydroelasticPipeline`."""

    with_fallback: bool = False
    """Compute Newton point contacts for eligible pairs without a surface.
    Unmarked finite primitives and meshes act as rigid surfaces when paired
    with a compliant shape. Explicit rigid shapes work in either mode.
    """

    default_dissipation: float = 10.0
    """Hunt–Crossley dissipation d [s/m] of a shape without a
    `drake:contact_dissipation` attribute. Pairs combine it as Drake does,
    weighted by the other shape's modulus. The solver's
    `DrakeParams.contact_dissipation` does not apply to hydroelastic
    contacts, so set both to the same value for consistent point and
    hydroelastic contact."""

    max_contacts_per_world: int | None = None
    """Contact capacity of the buffers `contacts()` allocates, per world
    [-]. The default sums element counts over the busiest world and adds
    Newton's estimate when point contacts share the buffer. Use the same
    capacity for `DrakeParams.max_rigid_contacts`."""

    max_active_pairs: int | None = None
    """Volume–volume and volume–plane active pair capacity [-]. `None`
    admits every candidate pair. Smaller values shrink the narrow-phase
    launch; pairs beyond the limit are dropped with a device warning."""

    max_candidates_per_world: int | None = None
    """Tetrahedron pairs with overlapping bounds the narrow phase can hold
    per world [-]; `None` uses eight times `max_contacts_per_world`, since
    bounds overlap for several times more pairs than produce a polygon.
    Candidates beyond the limit are dropped with a device warning."""

    output_contact_surface: bool = False
    """Also record each contact polygon's vertices and pressures, for
    `contact_surface_mesh` and tests."""

    def __post_init__(self) -> None:
        require_finite_float32(self.default_dissipation, "default_dissipation")
        if self.default_dissipation < 0.0:
            raise ValueError("default_dissipation must be non-negative.")
        for name in (
            "max_contacts_per_world",
            "max_active_pairs",
            "max_candidates_per_world",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or int(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or None.")


@wp.kernel
def _reset_point_contact_materials(
    count: wp.array[int],
    stiffness: wp.array[wp.float32],
    dissipation: wp.array[wp.float32],
    vertex_count: wp.array[int],
):
    """Mark the contacts already in the buffer as point contacts.

    One thread per contact slot. Another pipeline's contacts leave these
    arrays untouched, so a slot could still hold a hydroelastic face's
    stiffness from an earlier step; zero stiffness and -1 dissipation select
    the solver's point-contact materials.
    """
    i = wp.tid()
    if i < count[0]:
        stiffness[i] = wp.float32(0.0)
        dissipation[i] = wp.float32(-1.0)
        if i < vertex_count.shape[0]:
            vertex_count[i] = 0


@wp.kernel
def _warn_overflow(
    active_count: wp.array[int],
    active_capacity: int,
    candidate_count: wp.array[int],
    candidate_capacity: int,
    contact_count: wp.array[int],
    contact_capacity: int,
):
    """Report dropped pairs, candidates, or contacts on the device, so a
    captured graph can still warn."""
    if active_count[0] > active_capacity:
        wp.printf(
            "[WARNING] HydroelasticPipeline: %d shape pairs overlap, over "
            "max_active_pairs (%d); dropping the excess\n",
            active_count[0],
            active_capacity,
        )
    if candidate_count[0] > candidate_capacity:
        wp.printf(
            "[WARNING] HydroelasticPipeline: %d tetrahedron pairs overlap, "
            "over max_candidates_per_world * worlds (%d); dropping the "
            "excess\n",
            candidate_count[0],
            candidate_capacity,
        )
    if contact_count[0] > contact_capacity:
        wp.printf(
            "[WARNING] HydroelasticPipeline: %d contact faces, over the "
            "contact capacity (%d); dropping the excess\n",
            contact_count[0],
            contact_capacity,
        )


class HydroelasticPipeline:
    """Compute hydroelastic contact for eligible geometry pairs.

    A positive `drake:hydroelastic_modulus` selects a compliant field.
    Volume pairs intersect at equal pressure. A rigid surface clips against
    a compliant volume or half-space. Newton's explicit pair list supplies
    collision groups, body and world exclusions. With `with_fallback=True`
    a Newton collision pipeline writes point contacts for remaining pairs.
    The solver reads friction from the shapes and hydroelastic dissipation
    from the per-contact buffer.

    Example:

        hydro = HydroelasticPipeline(model)
        contacts = hydro.contacts()
        solver = SolverDrake(
            model,
            config=DrakeParams(max_rigid_contacts=hydro.max_contacts_per_world),
        )
        for _ in range(num_steps):
            hydro.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

    Args:
        model: The Newton model, with `drake:hydroelastic_*` attributes.
        config: Pipeline settings; `None` uses `HydroelasticConfig()`.

    Raises:
        ValueError: Invalid material, geometry, or missing compliant shape
            in surface-only mode.
        NotImplementedError: Unsupported compliant geometry or surface pair.
    """

    def __init__(self, model: Model, config: HydroelasticConfig | None = None):
        if config is None:
            config = HydroelasticConfig()
        if not isinstance(config, HydroelasticConfig):
            raise TypeError(
                "HydroelasticPipeline requires a HydroelasticConfig, got "
                f"{type(config).__name__}."
            )
        self.model = model
        self.config = config
        self.device = model.device

        # Reuse packed Warp arguments for alternating state and output buffers.
        # Bound the cache so replacing states cannot retain an entire rollout.
        device = self.device

        @lru_cache(maxsize=16)
        def prepare(kernel, dim, inputs):
            return wp.launch(
                kernel, dim, inputs=inputs, device=device, record_cmd=True
            )

        self._prepare_launch = prepare

        self.properties = read_shape_properties(model)
        geometries, shape_geometry, shape_half_space = (
            build_compliant_geometries(model, self.properties)
        )
        compliant = np.array(
            [p.is_compliant for p in self.properties], dtype=bool
        )
        self.soft_planes = shape_half_space & compliant
        for m in np.flatnonzero(self.soft_planes):
            thickness = self.properties[m].slab_thickness
            if not np.isfinite(thickness) or thickness <= 0:
                raise ValueError(
                    f"Shape {m}: compliant plane needs positive slab thickness."
                )
        if not compliant.any() and not config.with_fallback:
            raise ValueError(
                "A compliant shape or with_fallback=True is required."
            )
        self.geometries: list[CompliantGeometry] = geometries
        self.shape_geometry = shape_geometry
        self.shape_half_space = shape_half_space
        self.geometry = pack_geometries(geometries, shape_geometry, self.device)
        self.max_tets = max(
            (g.mesh.num_elements for g in geometries), default=0
        )

        pairs, kinds = self._candidate_pairs()
        self.candidate_pairs = pairs
        self.pair_kinds = kinds
        self.num_pairs = int(pairs.shape[0])
        self.has_half_space_pairs = bool(np.any(kinds == PAIR_KIND_HALF_SPACE))
        self.has_compliant_pairs = bool(np.any(kinds == PAIR_KIND_COMPLIANT))
        dissipation = self._pair_dissipation()

        finite = kinds == PAIR_KIND_RIGID_SURFACE
        self.rigid_surfaces = RigidSurfaces(model, pairs[finite, 1])
        self.rigid_pairs = wp.array(
            pairs[finite], dtype=wp.vec2i, device=self.device
        )
        self.rigid_dissipation = wp.array(
            dissipation[finite], dtype=float, device=self.device
        )
        slopes = [
            self.properties[m].modulus / self.properties[m].slab_thickness
            if self.soft_planes[m]
            else 0.0
            for m in pairs[finite, 0]
        ]
        self.plane_gradient_data = wp.array(
            [
                (
                    p.modulus / p.slab_thickness
                    if self.soft_planes[i]
                    else 0.0,
                    p.margin,
                )
                for i, p in enumerate(self.properties)
            ],
            dtype=wp.vec2,
            device=self.device,
        )
        self.plane_slopes = wp.array(slopes, dtype=float, device=self.device)
        self.plane_margins = wp.array(
            [self.properties[m].margin for m in pairs[finite, 0]],
            dtype=float,
            device=self.device,
        )
        pairs, kinds, dissipation = (
            pairs[~finite],
            kinds[~finite],
            dissipation[~finite],
        )
        self.volume_pair_count = len(pairs)
        self.point_pipeline = None
        worlds = max(int(model.world_count), 1)
        if config.with_fallback:
            remaining = self.remaining_shape_pairs()
            if len(remaining):
                self.point_pipeline = CollisionPipeline(
                    model,
                    broad_phase="explicit",
                    shape_pairs_filtered=remaining,
                    rigid_contact_max=(
                        config.max_contacts_per_world * worlds
                        if config.max_contacts_per_world
                        else None
                    ),
                )
        if config.max_active_pairs is None:
            self.active_capacity = max(self.volume_pair_count, 1)
        else:
            self.active_capacity = int(config.max_active_pairs)
        if config.max_contacts_per_world is None:
            self.max_contacts_per_world = self._estimate_contacts_per_world()
            if self.point_pipeline is not None:
                self.max_contacts_per_world += (
                    self.point_pipeline.rigid_contact_max + worlds - 1
                ) // worlds
        else:
            self.max_contacts_per_world = int(config.max_contacts_per_world)
        self.contact_capacity = self.max_contacts_per_world * max(
            int(model.world_count), 1
        )

        dev = self.device
        pair_data = HydroelasticPairData()
        pair_data.active_capacity = int(self.active_capacity)
        n = max(self.volume_pair_count, 1)
        pair_data.pair_shape_M = wp.array(
            np.resize(pairs[:, 0], n).astype(np.int32), dtype=int, device=dev
        )
        pair_data.pair_shape_N = wp.array(
            np.resize(pairs[:, 1], n).astype(np.int32), dtype=int, device=dev
        )
        pair_data.pair_kind = wp.array(
            np.resize(kinds, n).astype(np.int32), dtype=int, device=dev
        )
        pair_data.pair_dissipation = wp.array(
            np.resize(dissipation, n).astype(np.float32),
            dtype=wp.float32,
            device=dev,
        )
        pair_data.active_count = wp.zeros(1, dtype=int, device=dev)
        cap = self.active_capacity
        pair_data.active_pair = wp.zeros(cap, dtype=int, device=dev)
        pair_data.active_X_WM = wp.zeros(cap, dtype=wp.transform, device=dev)
        pair_data.active_X_MN = wp.zeros(cap, dtype=wp.transform, device=dev)
        pair_data.active_shapes = wp.zeros(cap, dtype=wp.vec4i, device=dev)
        pair_data.active_geoms = wp.zeros(cap, dtype=wp.vec2i, device=dev)
        pair_data.active_scalars = wp.zeros(cap, dtype=wp.vec2, device=dev)
        self.pair_data = pair_data

        if config.max_candidates_per_world is None:
            per_world = 8 * self.max_contacts_per_world
        else:
            per_world = int(config.max_candidates_per_world)
        self.candidate_capacity = per_world * max(int(model.world_count), 1)
        candidates = HydroelasticCandidates()
        candidates.capacity = int(self.candidate_capacity)
        candidates.count = wp.zeros(1, dtype=int, device=dev)
        candidates.record = wp.zeros(
            self.candidate_capacity, dtype=wp.vec3i, device=dev
        )
        self.candidates = candidates
        # The polygon kernel strides over the live candidates with at most
        # 256·1024 threads.
        self._polygon_threads = min(self.candidate_capacity, 256 * 1024)

        self._allocate_surface(max(self.contact_capacity, 1))

        self._outputs: dict[int, tuple[object, HydroelasticContactOutput]] = {}
        self._empty_tets = wp.empty(0, dtype=wp.vec2i, device=dev)
        self.last_contacts: Contacts | None = None

    def _allocate_surface(self, surface: int) -> None:
        """Allocate the polygon buffers for `surface` contacts (zero-length
        when the surface output is disabled)."""
        dev = self.device
        config = self.config
        self.surface_capacity = (
            int(surface) if config.output_contact_surface else 0
        )
        if config.output_contact_surface:
            self.surface_vertex_count = wp.zeros(surface, dtype=int, device=dev)
            self.surface_vertex_W = wp.zeros(
                MAX_POLYGON_VERTICES * surface, dtype=wp.vec3, device=dev
            )
            self.surface_vertex_pressure = wp.zeros(
                MAX_POLYGON_VERTICES * surface, dtype=wp.float32, device=dev
            )
            self.surface_tets = wp.zeros(surface, dtype=wp.vec2i, device=dev)
            self.surface_area = wp.zeros(surface, dtype=wp.float32, device=dev)
            self.surface_pressure = wp.zeros(
                surface, dtype=wp.float32, device=dev
            )
            self.surface_nhat_BA_W = wp.zeros(
                surface, dtype=wp.vec3, device=dev
            )
            # Display mesh: 8 points and 6 fan triangles per polygon.
            self.surface_points = wp.zeros(
                MAX_POLYGON_VERTICES * surface, dtype=wp.vec3, device=dev
            )
            self.surface_indices = wp.zeros(
                3 * (MAX_POLYGON_VERTICES - 2) * surface, dtype=int, device=dev
            )
        else:
            self.surface_vertex_count = wp.zeros(0, dtype=int, device=dev)
            self.surface_vertex_W = wp.zeros(0, dtype=wp.vec3, device=dev)
            self.surface_vertex_pressure = wp.zeros(
                0, dtype=wp.float32, device=dev
            )
            self.surface_tets = wp.zeros(0, dtype=wp.vec2i, device=dev)
            self.surface_area = wp.zeros(0, dtype=wp.float32, device=dev)
            self.surface_pressure = wp.zeros(0, dtype=wp.float32, device=dev)
            self.surface_nhat_BA_W = wp.zeros(0, dtype=wp.vec3, device=dev)
            self.surface_points = None
            self.surface_indices = None

    # -- Construction helpers ----------------------------------------------

    def _candidate_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Enumerate eligible (M, N) shape pairs and their kinds.

        M is the compliant shape with the lower index, or the compliant shape
        of a compliant/half-space pair. Returns int arrays of shape [P, 2]
        and [P].
        """
        source = self.model.shape_contact_pairs
        if source is None:
            raise ValueError(
                "HydroelasticPipeline requires model.shape_contact_pairs."
            )
        eligible_pairs = source.numpy().reshape(-1, 2)
        types = self.model.shape_type.numpy()
        rigid_types = {
            *COMPLIANT_GEO_TYPES,
            GeoType.CONE,
            GeoType.MESH,
            GeoType.CONVEX_MESH,
        }
        finite_rigid = [
            not p.is_compliant
            and types[i] in rigid_types
            and (p.rigid or self.config.with_fallback)
            for i, p in enumerate(self.properties)
        ]
        for i, p in enumerate(self.properties):
            if p.rigid and types[i] != GeoType.PLANE and not finite_rigid[i]:
                raise NotImplementedError(
                    f"Shape {i}: unsupported rigid surface."
                )
        pairs = []
        kinds = []
        remaining = []
        for a, b in eligible_pairs:
            m, n = (a, b) if self.properties[a].is_compliant else (b, a)
            if not self.properties[m].is_compliant:
                remaining.append((a, b))
                continue
            if self.shape_geometry[m] >= 0 and self.shape_geometry[n] >= 0:
                kind = PAIR_KIND_COMPLIANT
            elif (
                self.shape_geometry[m] >= 0
                and self.shape_half_space[n]
                and not self.soft_planes[n]
            ):
                kind = PAIR_KIND_HALF_SPACE
            elif finite_rigid[n]:
                kind = PAIR_KIND_RIGID_SURFACE
            elif (
                self.properties[n].is_compliant
                and not self.config.with_fallback
            ):
                raise NotImplementedError(
                    "Cannot compute a surface between a compliant half-space "
                    "and another compliant shape."
                )
            else:
                remaining.append((a, b))
                continue
            pairs.append((m, n))
            kinds.append(kind)
        self._remaining = np.asarray(remaining, dtype=np.int32).reshape(-1, 2)
        return (
            np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
            np.asarray(kinds, dtype=np.int64),
        )

    def _pair_dissipation(self) -> np.ndarray:
        """Drake's `GetCombinedHuntCrossleyDissipation` for every pair.

        With moduli E_M, E_N and per-shape dissipations d_M, d_N:
        d = (E_N d_M + E_M d_N)/(E_M + E_N); a half-space N gives d_M.
        """
        default = float(self.config.default_dissipation)
        count = int(self.model.shape_count)
        per_shape = np.full(count, default, dtype=np.float64)
        namespace = getattr(self.model, "drake", None)
        authored = getattr(namespace, "contact_dissipation", None)
        if authored is not None:
            values = np.asarray(authored.numpy(), dtype=np.float64).reshape(-1)
            if values.shape[0] != count:
                raise ValueError(
                    "drake:contact_dissipation requires one value per shape."
                )
            if not np.all(
                np.isfinite(values) & ((values == -1) | (values >= 0))
            ):
                raise ValueError(
                    "drake:contact_dissipation must be nonnegative or -1 "
                    "(unset)."
                )
            per_shape = np.where(values >= 0.0, values, default)
        out = np.zeros(self.num_pairs, dtype=np.float64)
        for i, (m, n) in enumerate(self.candidate_pairs):
            d_M = per_shape[m]
            if self.pair_kinds[i] != PAIR_KIND_COMPLIANT:
                out[i] = d_M
                continue
            E_M = self.geometries[self.shape_geometry[m]].modulus
            E_N = self.geometries[self.shape_geometry[n]].modulus
            out[i] = (E_N * d_M + E_M * per_shape[n]) / (E_M + E_N)
        return out

    def _estimate_contacts_per_world(self) -> int:
        """Sum the shapes' element counts over the busiest world's pairs."""
        model = self.model
        world_src = getattr(model, "shape_world", None)
        shape_world = (
            np.asarray(world_src.numpy(), dtype=np.int64)
            if world_src is not None
            else np.full(int(model.shape_count), -1, dtype=np.int64)
        )
        per_world: dict[int, int] = {}
        for (m, n), kind in zip(
            self.candidate_pairs, self.pair_kinds, strict=True
        ):
            tets = (
                self.geometries[self.shape_geometry[m]].mesh.num_elements
                if self.shape_geometry[m] >= 0
                else 0
            )
            if kind == PAIR_KIND_RIGID_SURFACE:
                tets += int(self.rigid_surfaces.triangle_count[n])
            if kind == PAIR_KIND_COMPLIANT:
                tets += self.geometries[
                    self.shape_geometry[n]
                ].mesh.num_elements
            world = (
                int(shape_world[m])
                if shape_world[m] >= 0
                else int(shape_world[n])
            )
            per_world[world] = per_world.get(world, 0) + tets
        return max(per_world.values(), default=1)

    # -- Buffers --------------------------------------------------------------

    def contacts(
        self,
        rigid_contact_max: int | None = None,
        *,
        requires_grad: bool | None = None,
    ) -> Contacts:
        """Allocate a `newton.Contacts` buffer sized for this pipeline.

        The buffer has per-contact stiffness and a `rigid_contact_dissipation`
        array [s/m], which the solver reads for hydroelastic contacts. With
        `output_contact_surface`, a buffer larger than any before it
        reallocates the surface output, so capture graphs after allocating
        every buffer.

        Args:
            rigid_contact_max: Capacity [-]; `None` uses this pipeline's
                `contact_capacity`. A buffer shared with a
                `newton.CollisionPipeline` (see `remaining_shape_pairs`)
                takes that pipeline's `rigid_contact_max`, which must then
                also hold the hydroelastic faces appended after it.
            requires_grad: Allocate gradients on the two witness points,
                normal and stiffness. Defaults to `model.requires_grad`.

        Returns:
            A new buffer on the model's device.
        """
        capacity = (
            self.contact_capacity
            if rigid_contact_max is None
            else int(rigid_contact_max)
        )
        if (
            self.config.output_contact_surface
            and capacity > self.surface_capacity
        ):
            # The polygon buffers must cover every slot of the buffer.
            self._allocate_surface(capacity)
            self._outputs.clear()
        if requires_grad is None:
            requires_grad = self.model.requires_grad
        contacts = Contacts(
            capacity,
            0,
            requires_grad=requires_grad,
            per_contact_shape_properties=True,
            device=self.device,
        )
        contacts.rigid_contact_dissipation = wp.full(
            capacity, -1.0, dtype=wp.float32, device=self.device
        )
        if requires_grad:
            # Newton only allocates gradients on soft contacts.
            for array in _contact_fields(contacts):
                array.requires_grad = True
        return contacts

    def remaining_shape_pairs(self) -> wp.array:
        """The model's contact pairs that this pipeline does not handle.

        `newton.CollisionPipeline(model, broad_phase="explicit",
        shape_pairs_filtered=pipeline.remaining_shape_pairs())` then produces
        point contacts for every other eligible pair and none for the
        hydroelastic ones, so both pipelines can fill one buffer: run Newton's
        `collide` first, then `collide(state, contacts, append=True)`.

        Returns:
            A `wp.vec2i` array of shape pairs on this pipeline's device.

        """
        return wp.array(self._remaining, dtype=wp.vec2i, device=self.device)

    def _output_for(
        self, contacts: Contacts, *, cache: bool
    ) -> HydroelasticContactOutput:
        """The kernel output struct aliasing `contacts`' arrays, cached per
        buffer."""
        cached = self._outputs.get(id(contacts)) if cache else None
        if cached is not None and cached[0] is contacts:
            return cached[1]
        stiffness = getattr(contacts, "rigid_contact_stiffness", None)
        if stiffness is None:
            raise ValueError(
                "HydroelasticPipeline.collide requires a Contacts buffer with "
                "per_contact_shape_properties=True; use pipeline.contacts()."
            )
        dissipation = getattr(contacts, "rigid_contact_dissipation", None)
        if dissipation is None:
            dissipation = wp.full(
                len(stiffness), -1.0, dtype=wp.float32, device=self.device
            )
            contacts.rigid_contact_dissipation = dissipation
        capacity = min(
            len(contacts.rigid_contact_shape0),
            len(stiffness),
            len(dissipation),
        )
        out = HydroelasticContactOutput()
        out.capacity = int(capacity)
        out.rigid_contact_count = contacts.rigid_contact_count
        out.rigid_contact_shape0 = contacts.rigid_contact_shape0
        out.rigid_contact_shape1 = contacts.rigid_contact_shape1
        out.rigid_contact_point0 = contacts.rigid_contact_point0
        out.rigid_contact_point1 = contacts.rigid_contact_point1
        out.rigid_contact_normal = contacts.rigid_contact_normal
        out.rigid_contact_margin0 = contacts.rigid_contact_margin0
        out.rigid_contact_margin1 = contacts.rigid_contact_margin1
        out.rigid_contact_stiffness = stiffness
        out.rigid_contact_dissipation = dissipation
        enabled = bool(self.config.output_contact_surface)
        if enabled and len(self.surface_vertex_count) < capacity:
            raise ValueError(
                "The contact surface buffers hold "
                f"{len(self.surface_vertex_count)} polygons but the Contacts "
                f"buffer has capacity {capacity}; use pipeline.contacts()."
            )
        out.surface_enabled = int(enabled)
        out.surface_vertex_count = self.surface_vertex_count
        out.surface_vertex_W = self.surface_vertex_W
        out.surface_vertex_pressure = self.surface_vertex_pressure
        out.surface_tets = self.surface_tets
        out.surface_area = self.surface_area
        out.surface_pressure = self.surface_pressure
        out.surface_nhat_BA_W = self.surface_nhat_BA_W
        out.gradient_tets = self._empty_tets
        if cache:
            self._outputs[id(contacts)] = (contacts, out)
        return out

    def _launch(self, kernel, dim, inputs):
        self._prepare_launch(kernel, dim, tuple(inputs)).launch()

    # -- Per-step ------------------------------------------------------------

    def collide(
        self, state, contacts: Contacts, *, append: bool = False
    ) -> None:
        """Compute this step's hydroelastic contacts into `contacts`.

        Reads `state.body_q`. Unless `append` is set, the buffer is cleared
        first; with it, contacts are added after those already present (from
        a `newton.CollisionPipeline` built on `remaining_shape_pairs`), whose
        per-contact stiffness and dissipation are reset so the solver treats
        them as point contacts.

        With a Warp tape and `contacts(requires_grad=True)`, propagate
        contact gradients to `state.body_q` and `model.shape_transform` if
        these require gradients. Use distinct states and contact buffers
        for each step. Keep the states, buffers and shape transforms
        unchanged through backward. Rotation gradients are tangent to
        the unit quaternion sphere. Derivatives hold the active
        tetrahedra, rigid triangles and polygon topology fixed. Materials,
        meshes, visualization and preexisting point contacts are constant.

        Args:
            state: The Newton state at step n.
            contacts: A buffer from `contacts()`, or any `newton.Contacts`
                with per-contact stiffness.
            append: Keep the contacts already in the buffer.

        Raises:
            NotImplementedError: A tape requests contact pose derivatives
                and the pipeline has automatic
                point fallback candidates. The check uses model topology.
            ValueError: `contacts` lacks per-contact stiffness,
                or exceeds the contact surface buffers.
        """
        tape = active_tape()
        # Taped buffers belong to individual steps. Let them expire with
        # the tape instead of caching the entire trajectory.
        out = self._output_for(contacts, cache=tape is None)
        if tape is None:
            self._collide(state, contacts, out, append, self._launch)
            return
        fields = _contact_fields(contacts)
        poses = [state.body_q, self.model.shape_transform]
        inputs = [x for x in poses if x.requires_grad]
        outputs = [x for x in fields if x.requires_grad]
        if inputs and outputs and self.point_pipeline is not None:
            raise NotImplementedError(
                "Contact pose gradients for automatic point fallback "
                "are unsupported."
            )
        with use_tape(None):
            if inputs and outputs:
                out.gradient_tets = wp.empty(
                    out.capacity,
                    dtype=wp.vec2i,
                    device=self.device,
                )

                def backward():
                    wp.launch(
                        contact_adjoint,
                        dim=out.capacity,
                        inputs=[
                            self.geometry,
                            self.rigid_surfaces._vertices,
                            self.plane_gradient_data,
                            self.model.shape_body,
                            *poses,
                            out,
                            *(x.grad for x in fields),
                            wp.vec4i(*(int(x.retain_grad) for x in fields)),
                            *(x.grad for x in poses),
                        ],
                        device=self.device,
                    )

                tape.record_func(backward, inputs + outputs)
            self._collide(
                state,
                contacts,
                out,
                append,
                partial(wp.launch, device=self.device),
            )

    def _collide(self, state, contacts, out, append, launch):
        if self.point_pipeline is not None:
            if append:
                raise ValueError(
                    "Automatic point contact fallback requires append=False."
                )
            self.point_pipeline.collide(state, contacts)
            append = True
        if append:
            launch(
                _reset_point_contact_materials,
                dim=out.capacity,
                inputs=[
                    contacts.rigid_contact_count,
                    out.rigid_contact_stiffness,
                    out.rigid_contact_dissipation,
                    self.surface_vertex_count,
                ],
            )
        else:
            contacts.clear()
        self.pair_data.active_count.zero_()
        self.candidates.count.zero_()
        model = self.model
        self.rigid_surfaces.launch(
            self.geometry,
            out,
            state.body_q,
            self.rigid_pairs,
            self.rigid_dissipation,
            self.plane_slopes,
            self.plane_margins,
        )
        if self.volume_pair_count > 0:
            launch(
                hydroelastic_cull_pairs,
                dim=self.volume_pair_count,
                inputs=[
                    self.geometry,
                    self.pair_data,
                    model.shape_body,
                    model.shape_transform,
                    state.body_q,
                ],
            )
            if self.has_half_space_pairs:
                launch(
                    hydroelastic_half_space_contacts,
                    dim=(self.active_capacity, self.max_tets),
                    inputs=[
                        self.geometry,
                        self.pair_data,
                        state.body_q,
                        out,
                    ],
                )
            if self.has_compliant_pairs:
                launch(
                    hydroelastic_find_candidates,
                    dim=(self.active_capacity, self.max_tets),
                    inputs=[
                        self.geometry,
                        self.pair_data,
                        self.candidates,
                    ],
                )
                launch(
                    hydroelastic_candidate_polygons,
                    dim=self._polygon_threads,
                    inputs=[
                        self.geometry,
                        self.pair_data,
                        state.body_q,
                        self.candidates,
                        out,
                        int(self._polygon_threads),
                    ],
                )
        launch(
            _warn_overflow,
            dim=1,
            inputs=[
                self.pair_data.active_count,
                int(self.active_capacity),
                self.candidates.count,
                int(self.candidate_capacity),
                contacts.rigid_contact_count,
                int(out.capacity),
            ],
        )
        self.last_contacts = contacts

    def contact_surface_mesh(self) -> tuple[wp.array, wp.array]:
        """Triangulate the last step's contact polygons for display.

        Returns:
            `(points, indices)` owned by the pipeline and rewritten on each
            call. For capacity S, points contains 8S world-frame positions
            [m] and indices contains 18S flat vertex indices (six fan
            triangles per slot). Unused triangles are degenerate.

        Raises:
            RuntimeError: The pipeline was built without
                `output_contact_surface`, or has not collided yet.
        """
        if self.surface_points is None:
            raise RuntimeError(
                "contact_surface_mesh requires "
                "HydroelasticConfig(output_contact_surface=True)."
            )
        if self.last_contacts is None:
            raise RuntimeError("contact_surface_mesh requires a collide call.")
        wp.launch(
            hydroelastic_surface_mesh,
            dim=self.surface_capacity,
            inputs=[
                self.last_contacts.rigid_contact_count,
                int(self.surface_capacity),
                self.surface_vertex_count,
                self.surface_vertex_W,
                self.surface_points,
                self.surface_indices,
            ],
            device=self.device,
        )
        return self.surface_points, self.surface_indices


__all__ = ["HydroelasticConfig", "HydroelasticPipeline"]
