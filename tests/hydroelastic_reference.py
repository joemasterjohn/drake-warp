"""Float64 reference of Drake's hydroelastic contact surface, for tests.

A direct numpy transcription of `field_intersection.cc` (every tetrahedron
pair, no bounding volumes) and of the half-space slice in
`mesh_plane_intersection.cc`, followed by Drake's face-to-contact-pair rule.
It keeps Drake's double-precision constants (1e-14 duplicate tolerance, face
area and gradient thresholds) so that the device implementation, which
adapts the duplicate tolerance to float32, can be checked against it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drake_warp.hydroelastic.geometry import CompliantGeometry
from drake_warp.hydroelastic.meshes import TET_FACE_VERTICES

COS_ALPHA = math.cos(5.0 * math.pi / 8.0)
DUPLICATE_EPS_SQUARED = 1e-14 * 1e-14
MIN_FACE_AREA = 1.0e-14
MIN_GRADIENT = 1.0e-14

# Drake's marching-tetrahedra tables (`mesh_plane_intersection.cc`).
TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
MARCHING_TETS_EDGE = (
    (),
    (0, 3, 2),
    (0, 1, 4),
    (4, 3, 2, 1),
    (1, 2, 5),
    (0, 3, 5, 1),
    (0, 2, 5, 4),
    (3, 5, 4),
    (3, 4, 5),
    (4, 5, 2, 0),
    (1, 5, 3, 0),
    (1, 5, 2),
    (1, 2, 3, 4),
    (0, 4, 1),
    (0, 2, 3),
    (),
)
MARCHING_TETS_FACE = (
    (),
    (2, 1, 3),
    (3, 0, 2),
    (2, 1, 3, 0),
    (3, 1, 0),
    (2, 1, 0, 3),
    (3, 1, 0, 2),
    (1, 0, 2),
    (2, 0, 1),
    (0, 1, 3, 2),
    (0, 1, 2, 3),
    (0, 1, 3),
    (3, 1, 2, 0),
    (2, 0, 3),
    (3, 1, 2),
    (),
)


@dataclass
class Pose:
    """A rigid transform X_AB as a rotation matrix and translation."""

    R: np.ndarray
    p: np.ndarray

    @staticmethod
    def from_transform(xform) -> Pose:
        """From a `wp.transform` (p, q) with q = (x, y, z, w)."""
        p = np.asarray([xform[0], xform[1], xform[2]], dtype=np.float64)
        x, y, z, w = (float(xform[i]) for i in range(3, 7))
        R = np.array(
            [
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - z * w),
                    2 * (x * z + y * w),
                ],
                [
                    2 * (x * y + z * w),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - x * w),
                ],
                [
                    2 * (x * z - y * w),
                    2 * (y * z + x * w),
                    1 - 2 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )
        return Pose(R, p)

    def inverse(self) -> Pose:
        return Pose(self.R.T, -self.R.T @ self.p)

    def __matmul__(self, other: Pose) -> Pose:
        return Pose(self.R @ other.R, self.R @ other.p + self.p)

    def point(self, q: np.ndarray) -> np.ndarray:
        return self.R @ q + self.p

    def vector(self, v: np.ndarray) -> np.ndarray:
        return self.R @ v


@dataclass
class ReferenceFace:
    """One contact polygon and Drake's derived contact-pair quantities."""

    tet_M: int
    tet_N: int
    vertices_M: np.ndarray  # [n, 3]
    area: float
    nhat_M: np.ndarray  # face normal n̂_BA in M
    centroid_M: np.ndarray
    p0: float
    g_M: float
    g_N: float

    @property
    def g(self) -> float:
        if math.isinf(self.g_N):
            return self.g_M
        return 1.0 / (1.0 / self.g_M + 1.0 / self.g_N)

    @property
    def fn0(self) -> float:
        return self.area * self.p0

    @property
    def stiffness(self) -> float:
        return self.area * self.g

    @property
    def phi0(self) -> float:
        return -self.p0 / self.g


def slice_tet_with_plane(p: np.ndarray, nhat: np.ndarray, point: np.ndarray):
    """Drake's `SliceTetrahedronWithPlane` on vertices p [4, 3]."""
    displacement = float(nhat @ point)
    distance = p @ nhat - displacement
    code = 0
    for i in range(4):
        if distance[i] > 0.0:
            code |= 1 << i
    vertices = []
    faces = []
    for edge, face in zip(
        MARCHING_TETS_EDGE[code], MARCHING_TETS_FACE[code], strict=True
    ):
        a, b = TET_EDGES[edge]
        t = distance[a] / (distance[a] - distance[b])
        vertices.append(p[a] + t * (p[b] - p[a]))
        faces.append(face)
    return vertices, faces


def remove_nearly_duplicate_vertices(vertices, faces):
    """Drake's `RemoveNearlyDuplicateVertices`, keeping faces aligned."""
    if len(vertices) <= 1:
        return vertices, faces
    out_v, out_f = [], []
    for v, f in zip(vertices, faces, strict=True):
        if out_v:
            d = v - out_v[-1]
            if d @ d < DUPLICATE_EPS_SQUARED:
                continue
        out_v.append(v)
        out_f.append(f)
    if len(out_v) >= 3:
        d = out_v[0] - out_v[-1]
        if d @ d < DUPLICATE_EPS_SQUARED:
            out_v.pop()
            out_f.pop()
    return out_v, out_f


def polygon_area_normal_centroid(vertices):
    """Drake's `PolygonSurfaceMesh::CalcAreaNormalAndCentroid`."""
    r_MA = vertices[0]
    normal = np.zeros(3)
    scaled_centroid = np.zeros(3)
    double_area = 0.0
    for v in range(1, len(vertices) - 1):
        r_MB, r_MC = vertices[v], vertices[v + 1]
        cross = np.cross(r_MB - r_MA, r_MC - r_MA)
        normal += cross
        magnitude = float(np.linalg.norm(cross))
        double_area += magnitude
        scaled_centroid += magnitude * (r_MA + r_MB + r_MC)
    area = double_area / 2.0
    norm = float(np.linalg.norm(normal))
    nhat = normal / norm if norm > 0.0 else normal
    if area != 0.0:
        centroid = scaled_centroid / 6.0 / area
    else:
        centroid = np.mean(np.asarray(vertices), axis=0)
    return area, nhat, centroid


def intersect_compliant(
    geom_M: CompliantGeometry,
    X_WM,
    geom_N: CompliantGeometry,
    X_WN,
) -> list[ReferenceFace]:
    """Drake's `IntersectCompliantVolumes` over every tetrahedron pair."""
    X_WM = Pose.from_transform(X_WM)
    X_WN = Pose.from_transform(X_WN)
    X_MN = X_WM.inverse() @ X_WN
    X_NM = X_MN.inverse()
    mesh_M, field_M = geom_M.mesh, geom_M.field
    mesh_N, field_N = geom_N.mesh, geom_N.field
    inward_N = mesh_N.inward_normals()
    p_NMo = X_NM.p
    faces_out: list[ReferenceFace] = []
    for tet_M in range(mesh_M.num_elements):
        grad_f0_M = field_M.gradients[tet_M]
        f0_Mo = field_M.values_at_Mo[tet_M]
        p_M = mesh_M.vertices[mesh_M.tets[tet_M]]
        for tet_N in range(mesh_N.num_elements):
            grad_f1_N = field_N.gradients[tet_N]
            grad_f1_M = X_MN.vector(grad_f1_N)
            f1_Mo = float(grad_f1_N @ p_NMo + field_N.values_at_Mo[tet_N])
            n_M = grad_f0_M - grad_f1_M
            magnitude = float(np.linalg.norm(n_M))
            if magnitude <= 0.0:
                continue
            nhat_M = n_M / magnitude
            p_MQ = ((f1_Mo - f0_Mo) / magnitude) * nhat_M
            if not nhat_M @ (grad_f0_M / np.linalg.norm(grad_f0_M)) > COS_ALPHA:
                continue
            reverse_N = X_NM.vector(-nhat_M)
            if (
                not reverse_N @ (grad_f1_N / np.linalg.norm(grad_f1_N))
                > COS_ALPHA
            ):
                continue
            vertices, faces = slice_tet_with_plane(p_M, nhat_M, p_MQ)
            vertices, faces = remove_nearly_duplicate_vertices(vertices, faces)
            if len(vertices) < 3:
                continue
            p_MV = [X_MN.point(v) for v in mesh_N.vertices[mesh_N.tets[tet_N]]]
            empty = False
            for face in range(4):
                p_MA = p_MV[(face + 1) % 4]
                outward_M = X_MN.vector(-inward_N[tet_N, face])
                distances = [float(outward_M @ (v - p_MA)) for v in vertices]
                new_v, new_f = [], []
                size = len(vertices)
                for i in range(size):
                    j = (i + 1) % size
                    if distances[i] <= 0.0:
                        new_v.append(vertices[i])
                        new_f.append(faces[i])
                        if distances[j] > 0.0:
                            wa = distances[j] / (distances[j] - distances[i])
                            new_v.append(
                                wa * vertices[i] + (1.0 - wa) * vertices[j]
                            )
                            new_f.append(face + 4)
                    elif distances[j] <= 0.0:
                        wa = distances[j] / (distances[j] - distances[i])
                        new_v.append(
                            wa * vertices[i] + (1.0 - wa) * vertices[j]
                        )
                        new_f.append(faces[i])
                vertices, faces = new_v, new_f
                if not vertices:
                    empty = True
                    break
            if empty:
                continue
            vertices, faces = remove_nearly_duplicate_vertices(vertices, faces)
            if len(vertices) < 3:
                continue
            area, nhat, centroid = polygon_area_normal_centroid(vertices)
            if not area > MIN_FACE_AREA:
                continue
            p0 = float(grad_f0_M @ centroid + f0_Mo)
            g_M = float(grad_f0_M @ nhat)
            g_N = float(-grad_f1_M @ nhat)
            if g_M < MIN_GRADIENT or g_N < MIN_GRADIENT:
                continue
            faces_out.append(
                ReferenceFace(
                    tet_M,
                    tet_N,
                    np.asarray(vertices),
                    area,
                    nhat,
                    centroid,
                    p0,
                    g_M,
                    g_N,
                )
            )
    return faces_out


def intersect_half_space(
    geom_M: CompliantGeometry, X_WM, X_WN
) -> list[ReferenceFace]:
    """Drake's `ComputeContactSurfaceFromCompliantVolumeRigidHalfSpace`."""
    X_WM = Pose.from_transform(X_WM)
    X_WN = Pose.from_transform(X_WN)
    X_MN = X_WM.inverse() @ X_WN
    nhat_M = X_MN.R[:, 2]
    p_MNo = X_MN.p
    mesh, field = geom_M.mesh, geom_M.field
    faces_out: list[ReferenceFace] = []
    for tet in range(mesh.num_elements):
        p = mesh.vertices[mesh.tets[tet]]
        vertices, _ = slice_tet_with_plane(p, nhat_M, p_MNo)
        if len(vertices) < 3:
            continue
        area, nhat, centroid = polygon_area_normal_centroid(vertices)
        if not area > MIN_FACE_AREA:
            continue
        grad = field.gradients[tet]
        p0 = float(grad @ centroid + field.values_at_Mo[tet])
        g_M = float(grad @ nhat)
        if g_M < MIN_GRADIENT:
            continue
        faces_out.append(
            ReferenceFace(
                tet,
                -1,
                np.asarray(vertices),
                area,
                nhat,
                centroid,
                p0,
                g_M,
                math.inf,
            )
        )
    return faces_out


__all__ = [
    "TET_FACE_VERTICES",
    "Pose",
    "ReferenceFace",
    "intersect_compliant",
    "intersect_half_space",
    "polygon_area_normal_centroid",
    "slice_tet_with_plane",
]
