"""Finite differences through clipped rigid triangles and point fallback."""

import unittest

import newton
import warp as wp

from drake_warp import HydroelasticConfig, HydroelasticPipeline
from drake_warp.hydroelastic import HydroelasticMesh
from drake_warp.hydroelastic.meshes import make_box_volume_mesh
from test_hydroelastic_gradients import _check_faces
from test_hydroelastic_surface import _add_body, _builder
from unittest_utils import add_function_test, get_test_devices


class TestHydroelasticGradientPaths(unittest.TestCase):
    pass


def _triangle_model(device, plane, authored=False):
    builder = _builder()
    soft = _add_body(builder, (0, 0, 0))
    attrs = {"drake:hydroelastic_modulus": 1e5}
    if plane:
        attrs["drake:hydroelastic_slab_thickness"] = 0.1
        builder.add_shape_plane(
            body=soft, xform=wp.transform_identity(), custom_attributes=attrs
        )
    elif authored:
        volume = make_box_volume_mesh((0.08, 0.065, 0.04))
        mesh = HydroelasticMesh(
            newton.TetMesh(volume.vertices, volume.tets.flatten())
        )
        builder.add_shape_mesh(soft, mesh=mesh, custom_attributes=attrs)
    else:
        builder.add_shape_box(
            soft, hx=0.08, hy=0.065, hz=0.04, custom_attributes=attrs
        )
    body = _add_body(builder, (0.01, 0.003, -0.006 if plane else 0.032))
    mesh = newton.Mesh(
        [
            (-0.083, -0.061, 0.012),
            (0.007, 0.073, -0.018),
            (0.087, -0.049, 0.004),
        ],
        [0, 1, 2],
        compute_inertia=False,
    )
    builder.add_shape_mesh(
        body, mesh=mesh, custom_attributes={"drake:hydroelastic_rigid": 1}
    )
    return builder.finalize(device=device)


def test_triangle_volume(test, device):
    _check_faces(test, _triangle_model(device, False))


def test_authored_mesh_shape_poses(test, device):
    _check_faces(
        test, _triangle_model(device, False, authored=True), shapes=True
    )


def test_triangle_plane(test, device):
    _check_faces(
        test,
        _triangle_model(device, True),
        minimum_faces=1,
        direction_scale=3.0,
    )


def test_point_fallback(test, device):
    builder = _builder()
    builder.add_ground_plane()
    body = _add_body(builder, (0, 0, 0.01))
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(
        model, HydroelasticConfig(with_fallback=True)
    )
    state = model.state(requires_grad=True)
    contacts = pipeline.contacts(requires_grad=True)
    contacts.rigid_contact_count.fill_(7)
    with (
        wp.Tape(),
        test.assertRaisesRegex(NotImplementedError, "point fallback"),
    ):
        pipeline.collide(state, contacts)
    test.assertEqual(contacts.rigid_contact_count.numpy()[0], 7)


for case in (
    test_triangle_volume,
    test_triangle_plane,
    test_authored_mesh_shape_poses,
    test_point_fallback,
):
    add_function_test(
        TestHydroelasticGradientPaths,
        case.__name__,
        case,
        devices=get_test_devices(),
    )
