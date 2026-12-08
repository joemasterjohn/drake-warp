"""Drop compliant spheres, boxes, and capsules onto a compliant slab.

Every shape is a Drake hydroelastic primitive (`drake:hydroelastic_modulus`)
and contacts come from `HydroelasticPipeline`, not Newton's collision
pipeline. The slab rests on the ground plane, a rigid half-space. The viewer
shows the contact surfaces as translucent red polygon meshes on top of the
shapes; `--hide-surface` turns that off.

Run headlessly with:
    uv run --extra examples python examples/hydroelastic_primitives.py \\
        --viewer null --num-frames 300 --test
"""

import newton
import newton.examples
import numpy as np
import warp as wp

from drake_warp import (
    DrakeParams,
    HydroelasticConfig,
    HydroelasticPipeline,
    SolverDrake,
)

MODULUS = 1.0e6  # hydroelastic modulus E of every shape [Pa]
SLAB_MODULUS = 5.0e6  # the slab is stiffer [Pa]
DISSIPATION = 10.0  # Hunt–Crossley dissipation d [s/m]
MU = 0.6  # friction [-]
DENSITY = 1000.0  # [kg/m³]
SLAB_HALF = (0.45, 0.45, 0.05)  # slab half extents [m]
RESOLUTION_HINT = 0.015  # sphere and capsule mesh edge length [m]
SPHERE_RADIUS = 0.04  # [m]
BOX_HALF = 0.04  # [m]
CAPSULE_RADIUS = 0.03  # [m]
CAPSULE_HALF_HEIGHT = 0.04  # [m]
COLUMNS = ((-0.2, -0.2), (0.2, -0.2), (-0.2, 0.2), (0.2, 0.2))
OBJECTS_PER_COLUMN = 3
FIRST_HEIGHT = 0.3  # center height of each column's lowest object [m]
SPACING = 0.18  # vertical pitch within a column [m]
SURFACE_COLOR = (0.9, 0.15, 0.1)
SEED = 1


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.show_surface = not (args is not None and args.hide_surface)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverDrake.register_custom_attributes(builder)
        builder.default_shape_cfg.mu = MU
        builder.default_shape_cfg.density = DENSITY
        builder.add_ground_plane()
        builder.add_shape_box(
            -1,
            hx=SLAB_HALF[0],
            hy=SLAB_HALF[1],
            hz=SLAB_HALF[2],
            xform=wp.transform(
                wp.vec3(0.0, 0.0, SLAB_HALF[2]), wp.quat_identity()
            ),
            color=wp.vec3(0.6, 0.6, 0.65),
            custom_attributes=self._hydro(SLAB_MODULUS),
        )
        self.slab_top = 2.0 * SLAB_HALF[2]

        rng = np.random.default_rng(SEED)
        for c, (x, y) in enumerate(COLUMNS):
            for i in range(OBJECTS_PER_COLUMN):
                dx, dy = rng.uniform(-0.01, 0.01, size=2)
                axis = wp.normalize(wp.vec3(*rng.normal(size=3)))
                xform = wp.transform(
                    wp.vec3(x + dx, y + dy, FIRST_HEIGHT + i * SPACING),
                    wp.quat_from_axis_angle(
                        axis, float(rng.uniform(0.0, 2.0 * np.pi))
                    ),
                )
                body = builder.add_body(xform=xform, label=f"object_{c}_{i}")
                kind = (c + i) % 3
                if kind == 0:
                    builder.add_shape_sphere(
                        body,
                        radius=SPHERE_RADIUS,
                        color=wp.vec3(0.25, 0.45, 0.85),
                        custom_attributes=self._hydro(MODULUS, RESOLUTION_HINT),
                    )
                elif kind == 1:
                    builder.add_shape_box(
                        body,
                        hx=BOX_HALF,
                        hy=BOX_HALF,
                        hz=BOX_HALF,
                        color=wp.vec3(0.85, 0.55, 0.2),
                        custom_attributes=self._hydro(MODULUS),
                    )
                else:
                    builder.add_shape_capsule(
                        body,
                        radius=CAPSULE_RADIUS,
                        half_height=CAPSULE_HALF_HEIGHT,
                        color=wp.vec3(0.3, 0.7, 0.35),
                        custom_attributes=self._hydro(MODULUS, RESOLUTION_HINT),
                    )
        self.model = builder.finalize()

        self.hydro = HydroelasticPipeline(
            self.model,
            HydroelasticConfig(
                default_dissipation=DISSIPATION,
                output_contact_surface=self.show_surface,
            ),
        )
        self.contacts = self.hydro.contacts()
        self.solver = SolverDrake(
            self.model,
            config=DrakeParams(
                contact_dissipation=DISSIPATION,
                max_rigid_contacts=self.hydro.max_contacts_per_world,
            ),
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )

        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.0, -1.8, 1.1), -25.0, 90.0)
        self.capture()

    @staticmethod
    def _hydro(modulus: float, hint: float | None = None) -> dict:
        attrs = {"drake:hydroelastic_modulus": modulus}
        if hint is not None:
            attrs["drake:hydroelastic_resolution_hint"] = hint
        return attrs

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
            # The capture ran one frame; start the replayed history afresh.
            self.solver.reset_runtime_state()
            newton.eval_fk(
                self.model,
                self.model.joint_q,
                self.model.joint_qd,
                self.state_0,
            )

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.hydro.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        if self.show_surface:
            # The polygons of the last substep's contact surfaces, fanned
            # into triangles. Both sides are drawn since the surface has no
            # consistent outward side to a viewer.
            points, indices = self.hydro.contact_surface_mesh()
            self.viewer.log_mesh(
                "hydroelastic_contact_surface",
                points,
                indices,
                color=SURFACE_COLOR,
                backface_culling=False,
                dynamic=True,
            )
        self.viewer.end_frame()

    # -- test ---------------------------------------------------------------

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        if not np.isfinite(body_q).all() or not np.isfinite(body_qd).all():
            raise ValueError("non-finite body state")
        # Every object came to rest on the slab or, having rolled off it, on
        # the ground plane: nothing sank through either, nothing is still
        # stacked high, and most of the pile stayed on the slab.
        z = body_q[:, 2]
        if (z < 0.02).any():
            raise ValueError(
                f"an object fell through the ground: {z.min():.3f}"
            )
        if (z > self.slab_top + 0.3).any():
            raise ValueError(f"an object is still high: {z.max():.3f}")
        on_slab = int((z > self.slab_top).sum())
        if on_slab < 0.75 * len(z):
            raise ValueError(
                f"only {on_slab} of {len(z)} objects stayed on the slab"
            )
        speed = np.linalg.norm(body_qd[:, :3], axis=1)
        if speed.max() > 0.05:
            raise ValueError(
                f"an object is still moving at {speed.max():.3f} m/s"
            )
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if not 0 < count <= self.hydro.contact_capacity:
            raise ValueError(f"unexpected contact count {count}")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument(
            "--hide-surface",
            action="store_true",
            help="Do not draw the hydroelastic contact surfaces.",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
