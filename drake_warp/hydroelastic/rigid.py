"""Rigid triangle contact with compliant tetrahedra and half-spaces.

Triangle winding gives the outward normal of rigid shape N. Coordinates for
clipping and affine pressure evaluation are expressed in compliant frame M.
For each accepted face, g = n̂_BA_M·∇p_M [Pa/m]. Only the compliant
partner contributes to 1/g. The shared emitter uses this g for both the
normal stiffness and the separation of the witness points.
"""

import numpy as np
import warp as wp
from newton import GeoType
from scipy.spatial import ConvexHull

from drake_warp.hydroelastic.geometry import read_shape_properties
from drake_warp.hydroelastic.kernels import (
    MIN_FACE_AREA,
    MIN_GRADIENT,
    HydroelasticContactOutput,
    HydroelasticGeometryData,
    Polygon,
    _aabb_overlap,
    _emit_contact,
    _is_normal_along_gradient,
    _shape_pose,
    _summarize_polygon,
    _tet_vertex,
)
from drake_warp.hydroelastic.meshes import (
    make_box_volume_mesh,
    make_capsule_volume_mesh,
    make_sphere_volume_mesh,
)

wp.set_module_options({"enable_backward": False})


def _convex_faces(points, max_vertices):
    """Return outward simplex indices, respecting Newton's hull vertex cap."""
    if not len(points):
        raise ValueError("A convex mesh requires vertices.")
    centered = points - points.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    rank = np.count_nonzero(singular > 1e-6 * singular[0])
    if rank < 2:
        return np.empty((0, 3), dtype=int)
    if rank == 2:
        rim = ConvexHull(centered @ axes[:2].T).vertices
        if 0 < max_vertices < len(rim):
            rim = rim[
                np.linspace(
                    0, len(rim), max_vertices, endpoint=False, dtype=int
                )
            ]
        faces = np.column_stack(
            (np.full(len(rim) - 2, rim[0]), rim[1:-1], rim[2:])
        )
        return np.concatenate((faces, faces[:, ::-1]))
    # Qhull TA counts vertices added after the initial four, as in Newton.
    options = f"TA{max_vertices - 4}" if 4 <= max_vertices < len(points) else ""
    hull = ConvexHull(centered, qhull_options=options)
    indices = hull.simplices.copy()
    faces = centered[indices]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    reverse = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0.0
    indices[reverse] = indices[reverse, ::-1]
    return indices


def make_rigid_surface(geo_type, scale, resolution_hint, source=None):
    """Return outward-wound triangles [F, 3, 3] in shape coordinates [m]."""
    scale = np.asarray(scale, dtype=float)
    r, h = scale[:2]
    hint = resolution_hint if resolution_hint > 0 else r
    if geo_type in (GeoType.MESH, GeoType.CONVEX_MESH):
        points = np.asarray(source.vertices, dtype=float)
        if geo_type == GeoType.CONVEX_MESH:
            indices = _convex_faces(points, source.maxhullvert)
        else:
            indices = np.asarray(source.indices).reshape(-1, 3)
        if np.prod(scale) < 0:
            indices = indices[:, ::-1]
        return points[indices] * scale
    if geo_type == GeoType.BOX:
        volume = make_box_volume_mesh(scale)
    elif geo_type in (GeoType.SPHERE, GeoType.ELLIPSOID):
        radius = max(scale) if geo_type == GeoType.ELLIPSOID else r
        volume = make_sphere_volume_mesh(radius, hint)
        triangles = volume.vertices[volume.boundary_triangles()]
        if geo_type == GeoType.ELLIPSOID:
            triangles *= scale / radius
        return triangles
    elif geo_type == GeoType.CAPSULE:
        volume = make_capsule_volume_mesh(r, 2 * h, hint)
    elif geo_type in (GeoType.CYLINDER, GeoType.CONE):
        count = max(3, min(706, int(np.ceil(2 * np.pi * r / hint))))
        theta = np.arange(count) * (2 * np.pi / count)
        base = np.column_stack(
            (r * np.cos(theta), r * np.sin(theta), np.full(count, -h))
        )
        tip = np.array([0.0, 0.0, h])
        top = base + 2 * tip
        faces = []
        for i in range(count):
            j = (i + 1) % count
            faces.append((-tip, base[j], base[i]))
            if geo_type == GeoType.CONE:
                faces.append((base[i], base[j], tip))
            else:
                faces.extend(
                    (
                        (base[i], base[j], top[j]),
                        (base[i], top[j], top[i]),
                        (tip, top[i], top[j]),
                    )
                )
        return np.asarray(faces)
    else:
        raise ValueError(f"Unsupported finite rigid shape {geo_type}")
    return volume.vertices[volume.boundary_triangles()]


@wp.func
def _clip(poly: Polygon, normal: wp.vec3, origin: wp.vec3, clip_face: int):
    """Keep normal·(x − origin) ≤ 0, inserting only strict edge crossings."""
    result = Polygon()
    for i in range(poly.n):
        a = poly.p[i]
        b = poly.p[(i + 1) % poly.n]
        da = wp.dot(normal, a - origin)
        db = wp.dot(normal, b - origin)
        face = (poly.faces >> (3 * i)) & 7
        if da <= 0.0:
            label = face
            if da == 0.0 and db > 0.0:
                label = clip_face
            result.faces |= label << (3 * result.n)
            result.p[result.n] = a
            result.n += 1
        if (da < 0.0 and db > 0.0) or (da > 0.0 and db < 0.0):
            label = face
            if da < 0.0:
                label = clip_face
            result.faces |= label << (3 * result.n)
            result.p[result.n] = a + (da / (da - db)) * (b - a)
            result.n += 1
    return result


@wp.func
def rigid_triangle_tet_contact(
    poly: Polygon, geom: HydroelasticGeometryData, tet: int
):
    """Intersect an outward-wound triangle in M with global packed tet."""
    a, b, c = poly.p[0], poly.p[1], poly.p[2]
    winding = wp.cross(b - a, c - a)
    for f in range(4):
        origin = _tet_vertex(geom, tet, (f + 1) % 4)
        normal = -geom.tet_inward_normal_M[4 * tet + f]
        # On a shared plane use the tet into which the rigid normal points.
        if (
            wp.dot(normal, winding) > 0.0
            and wp.dot(normal, a - origin) == 0.0
            and wp.dot(normal, b - origin) == 0.0
            and wp.dot(normal, c - origin) == 0.0
        ):
            return Polygon()
        poly = _clip(poly, normal, origin, f)
        if poly.n < 3:
            return Polygon()
    return poly


@wp.func
def rigid_triangle_half_space_contact(poly: Polygon, margin: float):
    return _clip(poly, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, margin), 0)


@wp.func
def _rigid_triangle(vertices: wp.array[wp.vec3], tri: int, X_MN: wp.transform):
    """Transform the N-frame face to M, retaining its three edge labels."""
    triangle = Polygon()
    triangle.faces = 4 | (5 << 3) | (6 << 6)
    triangle.n = 3
    start = 3 * tri
    for j in range(3):
        triangle.p[j] = wp.transform_point(X_MN, vertices[start + j])
    a = vertices[start]
    normal_N = wp.cross(vertices[start + 1] - a, vertices[start + 2] - a)
    return triangle, wp.normalize(wp.transform_vector(X_MN, normal_N))


@wp.kernel
def _contacts(
    geom: HydroelasticGeometryData,
    out: HydroelasticContactOutput,
    body_q: wp.array[wp.transform],
    pairs: wp.array[wp.vec2i],
    dissipation: wp.array[float],
    slope: wp.array[float],
    margin: wp.array[float],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    ranges: wp.array[wp.vec2i],
    vertices: wp.array[wp.vec3],
    subtrees: int,
):
    """Intersect one triangle with a disjoint subtree of the volume BVH.

    Each bit of the subtree index selects a child. A shallow leaf belongs
    to the thread whose remaining bits are zero. Every leaf has one owner.
    """
    pair, face, subtree = wp.tid()
    m, n = pairs[pair][0], pairs[pair][1]
    if slope[pair] != 0.0 and subtree != 0:
        return
    tri = ranges[n][0] + face
    if face >= ranges[n][1]:
        return
    X_WM = _shape_pose(m, shape_body, shape_transform, body_q)
    X_MN = wp.transform_multiply(
        wp.transform_inverse(X_WM),
        _shape_pose(n, shape_body, shape_transform, body_q),
    )
    triangle, nhat = _rigid_triangle(vertices, tri, X_MN)
    a, b, c = triangle.p[0], triangle.p[1], triangle.p[2]
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    node = int(-1)
    end = int(0)
    if slope[pair] == 0.0:
        g = geom.shape_geometry[m]
        node = geom.geom_bvh_start[g]
        owners = subtrees
        while owners > 1 and geom.bvh_tet[node] < 0:
            if not _aabb_overlap(lo, hi, geom.bvh_lo[node], geom.bvh_hi[node]):
                return
            node += 1
            if subtree & 1:
                node = geom.bvh_skip[node]
            subtree = subtree >> 1
            owners = owners >> 1
        if subtree != 0:
            return
        end = geom.bvh_skip[node]
    while node < end:
        tet = int(-1)
        grad = wp.vec3(0.0, 0.0, -slope[pair])
        intercept = float(0.0)
        if node >= 0:
            if not _aabb_overlap(lo, hi, geom.bvh_lo[node], geom.bvh_hi[node]):
                node = geom.bvh_skip[node]
                continue
            tet = geom.bvh_tet[node]
        node += 1
        if slope[pair] == 0.0:
            if tet < 0:
                continue
            grad = geom.tet_grad_p_M[tet]
            intercept = geom.tet_p_Mo[tet]
        if not _is_normal_along_gradient(nhat, grad):
            continue
        poly = Polygon()
        if tet < 0:
            poly = rigid_triangle_half_space_contact(triangle, margin[pair])
        else:
            poly = rigid_triangle_tet_contact(triangle, geom, tet)
        if poly.n >= 3:
            summary = _summarize_polygon(poly)
            summary.nhat = nhat
            gradient = wp.dot(grad, nhat)
            pressure = wp.dot(grad, summary.centroid) + intercept
            if summary.area > MIN_FACE_AREA and gradient >= MIN_GRADIENT:
                _emit_contact(
                    out,
                    m,
                    n,
                    shape_body[m],
                    shape_body[n],
                    body_q,
                    X_WM,
                    poly,
                    summary,
                    grad,
                    intercept,
                    pressure,
                    gradient,
                    dissipation[pair],
                    tet,
                    -1,
                    tri,
                )


class RigidSurfaces:
    """Packed rigid triangles and per-shape host counts and radii."""

    def __init__(self, model, shape_ids):
        self.model = model
        types = model.shape_type.numpy()
        scales = model.shape_scale.numpy()
        props = read_shape_properties(model)
        self.triangle_count = np.zeros(model.shape_count, dtype=np.int32)
        self.bounding_radius = np.zeros(model.shape_count)
        parts = []
        ranges = np.zeros((model.shape_count, 2), dtype=np.int32)
        cached = {}
        offset = 0
        for s in sorted(set(shape_ids)):
            source = model.shape_source[s]
            key = (
                types[s],
                tuple(scales[s]),
                props[s].resolution_hint,
                id(source),
            )
            if key not in cached:
                faces = make_rigid_surface(
                    types[s], scales[s], props[s].resolution_hint, source
                )
                parts.append(faces.reshape(-1, 3))
                radius = np.max(np.linalg.norm(faces, axis=2), initial=0.0)
                cached[key] = offset, len(faces), radius
                offset += len(faces)
            start, count, radius = cached[key]
            ranges[s] = start, count
            self.triangle_count[s] = count
            self.bounding_radius[s] = radius
        self._ranges = wp.array(ranges, dtype=wp.vec2i, device=model.device)
        self._vertices = wp.array(
            np.concatenate(parts) if parts else np.empty((0, 3)),
            dtype=wp.vec3,
            device=model.device,
        )
        self._max_faces = int(self.triangle_count.max(initial=0))

    def launch(
        self, geom, out, body_q, pairs, dissipation, pressure_slope, margin
    ):
        """Append contacts for ordered (compliant, rigid) device shape pairs.

        Per-pair float32 pressure_slope [Pa/m] is positive for a soft plane
        and zero for a tet mesh. Dissipation [s/m] and margin [m] are per pair.
        Margin offsets the clipping plane while pressure remains −slope·z.
        """
        if len(pairs) and self._max_faces:
            subtrees = 1
            if self.model.device.is_cuda:
                # Spend spare lanes on independent BVH branches when the
                # pair and face dimensions supply too little parallel work.
                faces = len(pairs) * self._max_faces
                width = max(
                    32, min(1024, 2048 * self.model.device.sm_count // faces)
                )
                subtrees = 1 << (width.bit_length() - 1)
            wp.launch(
                _contacts,
                (len(pairs), self._max_faces, subtrees),
                inputs=[
                    geom,
                    out,
                    body_q,
                    pairs,
                    dissipation,
                    pressure_slope,
                    margin,
                    self.model.shape_body,
                    self.model.shape_transform,
                    self._ranges,
                    self._vertices,
                    subtrees,
                ],
                device=self.model.device,
            )
