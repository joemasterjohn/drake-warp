"""Analytic face load and orientation tests for the finite rigid narrow phase."""

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import HydroelasticConfig
from drake_warp.hydroelastic.geometry import (
    HydroelasticShapeProperties,
    make_compliant_geometry,
    pack_geometries,
)
from drake_warp.hydroelastic.kernels import HydroelasticContactOutput
from drake_warp.hydroelastic.rigid import RigidSurfaces, make_rigid_surface
from test_hydroelastic_surface import _add_body, _builder, _collide, _slab
from unittest_utils import add_function_test, get_test_devices


class TestRigidHydroelastic(unittest.TestCase):
    pass


def _output(device):
    out = HydroelasticContactOutput()
    out.capacity = 256
    out.surface_enabled = 1
    for name, field in HydroelasticContactOutput.vars.items():
        if name not in ("capacity", "surface_enabled"):
            setattr(
                out,
                name,
                wp.zeros(
                    8 * out.capacity, dtype=field.type.dtype, device=device
                ),
            )
    return out


def test_bottom_face(test, device):
    for half_space, margin in ((False, 0.0), (True, 0.0), (True, 0.06)):
        builder = newton.ModelBuilder()
        if half_space:
            builder.add_ground_plane()
        else:
            builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=1.0)
        height = (0.15 if margin else -0.15) if half_space else 0.85
        builder.add_shape_box(
            -1,
            hx=0.1,
            hy=0.1,
            hz=0.1,
            xform=wp.transform((0.0, 0.0, height), wp.quat_identity()),
        )
        model = builder.finalize(device=device)
        surfaces = RigidSurfaces(model, [1])
        volumes = (
            []
            if half_space
            else [
                make_compliant_geometry(
                    0,
                    newton.GeoType.BOX,
                    [1.0, 1.0, 1.0],
                    HydroelasticShapeProperties(100.0, 1.0, 0.0, 0),
                )
            ]
        )
        geom = pack_geometries(volumes, [-1 if half_space else 0, -1], device)
        out = _output(device)
        surfaces.launch(
            geom,
            out,
            model.state().body_q,
            wp.array([[0, 1]], dtype=wp.vec2i, device=device),
            wp.array([0.3], dtype=float, device=device),
            wp.array(
                [100.0 if half_space else 0.0], dtype=float, device=device
            ),
            wp.array([margin], dtype=float, device=device),
        )
        count = out.rigid_contact_count.numpy()[0]
        test.assertGreater(count, 0)
        area = out.surface_area.numpy()[:count]
        test.assertAlmostEqual(area.sum(), 0.04, places=6)
        np.testing.assert_allclose(
            out.surface_pressure.numpy()[:count],
            -5.0 if margin else 25.0,
            atol=1.0e-5,
        )
        np.testing.assert_allclose(
            out.rigid_contact_normal.numpy()[:count],
            np.tile([0.0, 0.0, 1.0], (count, 1)),
            atol=1.0e-6,
        )
        test.assertAlmostEqual(
            out.rigid_contact_stiffness.numpy()[:count].sum(), 4.0, places=5
        )


def test_surface_winding(test, device):
    vertices = np.array(
        [[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], dtype=np.float32
    )
    indices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    mesh = newton.Mesh(vertices, indices, compute_inertia=False)
    for kind in (
        "BOX",
        "SPHERE",
        "CYLINDER",
        "CONE",
        "CAPSULE",
        "ELLIPSOID",
        "MESH",
        "CONVEX_MESH",
    ):
        scale = (-1, 2, 3) if kind.endswith("MESH") else (1.0, 2.0, 3.0)
        triangles = make_rigid_surface(
            getattr(newton.GeoType, kind), scale, 1.0, mesh
        )
        a, b, c = triangles.transpose(1, 0, 2)
        test.assertTrue(
            np.all(np.einsum("ij,ij->i", np.cross(b - a, c - a), a) > 0.0), kind
        )


def test_scaled_oblique_margin(test, device):
    # z = x − 1. Cutting at z = 1/2 removes a triangle with 1/16 the area.
    for size in (0.001, 1.0, 100.0):
        vertices = size * np.array(
            [[0.0, 0.0, -1.0], [0.0, 2.0, -1.0], [2.0, 0.0, 1.0]]
        )
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        mesh = newton.Mesh(vertices, [0, 1, 2], compute_inertia=False)
        builder.add_shape_mesh(-1, mesh=mesh)
        model = builder.finalize(device=device)
        out = _output(device)
        surfaces = RigidSurfaces(model, [1])
        geom = pack_geometries([], [-1, -1], device)
        surfaces.launch(
            geom,
            out,
            model.state().body_q,
            wp.array([[0, 1]], dtype=wp.vec2i, device=device),
            wp.array([0.0], dtype=float, device=device),
            wp.array([100.0 / size], dtype=float, device=device),
            wp.array([0.5 * size], dtype=float, device=device),
        )
        test.assertEqual(out.rigid_contact_count.numpy()[0], 1)
        test.assertEqual(out.surface_vertex_count.numpy()[0], 4)
        np.testing.assert_allclose(
            out.surface_area.numpy()[0] / size**2,
            2 * np.sqrt(2) * 15 / 16,
            rtol=2e-6,
        )
        np.testing.assert_allclose(
            sorted(out.surface_vertex_pressure.numpy()[:4]),
            [-50.0, -50.0, 100.0, 100.0],
            atol=3.0e-5,
        )


for case in (
    test_bottom_face,
    test_surface_winding,
    test_scaled_oblique_margin,
):
    add_function_test(
        TestRigidHydroelastic, case.__name__, case, devices=get_test_devices()
    )


def test_pipeline_rigid_and_fallback(test, device):
    builder = _builder()
    _slab(builder, half=0.25, hz=1 / 16)
    plane = builder.add_ground_plane()
    rotation = wp.quat(0.5, 0.5, 0.5, 0.5)
    boxes = []
    for pos in ((0.0, 0.0, (1 / 8 + 1 / 32 - 1 / 128)), (1.0, 0.0, 1 / 64)):
        body = _add_body(builder, pos, rotation)
        boxes.append(
            builder.add_shape_box(body, hx=1 / 16, hy=1 / 32, hz=1 / 64)
        )
    builder.add_shape_collision_filter_pair(plane, boxes[0])
    model = builder.finalize(device=device)
    pipeline, contacts, state, _ = _collide(
        model,
        HydroelasticConfig(with_fallback=True, output_contact_surface=True),
    )
    rigid = pipeline.rigid_surfaces
    test.assertEqual(len(rigid._vertices), 3 * rigid.triangle_count[boxes[0]])

    def check():
        n = contacts.rigid_contact_count.numpy()[0]
        ids = np.sort(
            np.column_stack(
                (
                    contacts.rigid_contact_shape0.numpy()[:n],
                    contacts.rigid_contact_shape1.numpy()[:n],
                )
            ),
            axis=1,
        )
        faces = np.all(ids == [0, boxes[0]], axis=1)
        points = np.all(ids == [plane, boxes[1]], axis=1)
        test.assertTrue(
            faces.any() and points.any() and (faces | points).all(),
            ids.tolist(),
        )
        counts = pipeline.surface_vertex_count.numpy()[:n]
        test.assertTrue(
            (counts[faces] >= 3).all() and (counts[points] == 0).all()
        )
        area = pipeline.surface_area.numpy()[:n][faces]
        np.testing.assert_allclose(area.sum(), 4 / 16 / 64, rtol=1e-5)
        np.testing.assert_allclose(
            pipeline.surface_pressure.numpy()[:n][faces], 125000.0, rtol=2e-5
        )
        p_R = contacts.rigid_contact_point1.numpy()[:n][faces]
        # The rigid witness is half a penetration below its bottom face.
        np.testing.assert_allclose(p_R[:, 1], -1 / 32 - 1 / 256, atol=2e-6)

    check()
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            pipeline.collide(state, contacts)

        def collide():
            wp.capture_launch(capture.graph)
    else:

        def collide():
            pipeline.collide(state, contacts)

    poses = state.body_q.numpy().copy()
    lifted = poses.copy()
    lifted[:, 2] += 1.0
    state.body_q.assign(lifted)
    collide()
    test.assertEqual(contacts.rigid_contact_count.numpy()[0], 0)
    state.body_q.assign(poses)
    collide()
    check()


add_function_test(
    TestRigidHydroelastic,
    "test_pipeline_rigid_and_fallback",
    test_pipeline_rigid_and_fallback,
    devices=get_test_devices(),
)


def test_pipeline_soft_plane_mesh(test, device):
    builder = _builder()
    builder.add_shape_plane(
        width=0.0,
        length=0.0,
        custom_attributes={
            "drake:hydroelastic_modulus": 100.0,
            "drake:hydroelastic_slab_thickness": 0.5,
            "drake:hydroelastic_margin": 0.02,
        },
    )
    mesh = newton.Mesh(
        np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        [0, 1, 2],
        compute_inertia=False,
    )
    body = _add_body(builder, (0.0, 0.0, 0.01))
    builder.add_shape_mesh(
        body, mesh=mesh, custom_attributes={"drake:hydroelastic_rigid": True}
    )
    pipeline, contacts, _, n = _collide(builder.finalize(device=device))
    test.assertEqual(n, 1)
    np.testing.assert_allclose(
        pipeline.surface_pressure.numpy()[0], -2.0, rtol=1e-6
    )
    np.testing.assert_allclose(
        contacts.rigid_contact_stiffness.numpy()[0], 100.0, rtol=1e-6
    )


add_function_test(
    TestRigidHydroelastic,
    "test_pipeline_soft_plane_mesh",
    test_pipeline_soft_plane_mesh,
    devices=get_test_devices(),
)
