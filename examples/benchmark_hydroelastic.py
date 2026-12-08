"""Time DrakeWarp's hydroelastic contact against Newton's SDF hydroelastic.

Builds the same scene twice, once with `drake:hydroelastic_*` attributes for
`HydroelasticPipeline` and once with Newton's `is_hydroelastic` SDF shapes
for `newton.CollisionPipeline`, replicates it over `--worlds` worlds, and
times one collision pass of each at a fixed pose, after warmup, with the
device synchronized. Both outputs are per-face contacts, so the contact
counts per world measure the refinement each setting produced. Newton's SDF
pipeline needs CUDA.

    uv run python examples/benchmark_hydroelastic.py --worlds 256 \\
        --hint 0.01 --sdf-resolution 64
"""

from __future__ import annotations

import argparse
import time

import newton
import numpy as np
import warp as wp
from newton.geometry import HydroelasticSDF

from drake_warp import HydroelasticConfig, HydroelasticPipeline, SolverDrake

MODULUS = 1.0e6  # [Pa]
GAP = 0.01  # Newton SDF narrow band and contact gap [m]
SLAB_HALF = (0.3, 0.3, 0.05)
SPHERE_RADIUS = 0.05
BOX_HALF = 0.04
CAPSULE_RADIUS = 0.03
CAPSULE_HALF_HEIGHT = 0.05
PENETRATION = 0.002  # [m]


def _place(builder, kind: str, position, rotation, attrs, cfg):
    body = builder.add_body(xform=wp.transform(wp.vec3(*position), rotation))
    if kind == "sphere":
        builder.add_shape_sphere(
            body, radius=SPHERE_RADIUS, cfg=cfg, custom_attributes=attrs
        )
    elif kind == "box":
        builder.add_shape_box(
            body,
            hx=BOX_HALF,
            hy=BOX_HALF,
            hz=BOX_HALF,
            cfg=cfg,
            custom_attributes=attrs,
        )
    else:
        builder.add_shape_capsule(
            body,
            radius=CAPSULE_RADIUS,
            half_height=CAPSULE_HALF_HEIGHT,
            cfg=cfg,
            custom_attributes=attrs,
        )


def _world(use_drake: bool, hint: float, sdf_resolution: int):
    """One world: a sphere, a box, and a capsule pressed into a slab."""
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    if use_drake:
        cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5)
        shape_attrs = {
            "drake:hydroelastic_modulus": MODULUS,
            "drake:hydroelastic_resolution_hint": hint,
        }
        slab_attrs = {"drake:hydroelastic_modulus": MODULUS}
    else:
        cfg = newton.ModelBuilder.ShapeConfig(
            density=1000.0,
            mu=0.5,
            is_hydroelastic=True,
            sdf_max_resolution=sdf_resolution,
            sdf_narrow_band_range=(-GAP, GAP),
            gap=GAP,
            kh=MODULUS / SLAB_HALF[2],
        )
        shape_attrs = None
        slab_attrs = None
    top = 2.0 * SLAB_HALF[2]
    builder.add_shape_box(
        -1,
        hx=SLAB_HALF[0],
        hy=SLAB_HALF[1],
        hz=SLAB_HALF[2],
        xform=wp.transform(wp.vec3(0.0, 0.0, SLAB_HALF[2]), wp.quat_identity()),
        cfg=cfg,
        custom_attributes=slab_attrs,
    )
    tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
    _place(
        builder,
        "sphere",
        (-0.15, 0.0, top + SPHERE_RADIUS - PENETRATION),
        wp.quat_identity(),
        shape_attrs,
        cfg,
    )
    _place(
        builder,
        "box",
        (0.0, 0.0, top + BOX_HALF - PENETRATION),
        wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4),
        shape_attrs,
        cfg,
    )
    _place(
        builder,
        "capsule",
        (0.15, 0.0, top + CAPSULE_RADIUS + 0.04 - PENETRATION),
        tilt,
        shape_attrs,
        cfg,
    )
    return builder


def _time(fn, iterations: int, device) -> float:
    """Average wall time of `fn` [ms] after one warmup call."""
    fn()
    wp.synchronize_device(device)
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    wp.synchronize_device(device)
    return 1.0e3 * (time.perf_counter() - start) / iterations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--hint",
        type=float,
        default=0.01,
        help="drake:hydroelastic_resolution_hint for spheres and capsules [m]",
    )
    parser.add_argument(
        "--sdf-resolution",
        type=int,
        default=64,
        help="Newton sdf_max_resolution of every shape",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--skip-newton", action="store_true", help="Time only DrakeWarp."
    )
    args = parser.parse_args()
    device = wp.get_device(args.device)
    rows = []

    scene = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(scene)
    scene.replicate(_world(True, args.hint, args.sdf_resolution), args.worlds)
    model = scene.finalize(device=device)
    hydro = HydroelasticPipeline(model, HydroelasticConfig())
    contacts = hydro.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    tets = {
        g.shape: g.mesh.num_elements
        for g in hydro.geometries
        if g.shape < model.shape_count // args.worlds
    }
    ms = _time(lambda: hydro.collide(state, contacts), args.iterations, device)
    count = int(contacts.rigid_contact_count.numpy()[0])
    rows.append(("DrakeWarp hydroelastic", ms, count / args.worlds, str(tets)))

    if not args.skip_newton and device.is_cuda:
        scene = newton.ModelBuilder()
        scene.replicate(
            _world(False, args.hint, args.sdf_resolution), args.worlds
        )
        model = scene.finalize(device=device)
        pipeline = newton.CollisionPipeline(
            model,
            rigid_contact_max=max(count * 4, 1024),
            broad_phase="explicit",
            sdf_hydroelastic_config=HydroelasticSDF.Config(
                reduce_contacts=False
            ),
        )
        newton_contacts = pipeline.contacts()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        ms = _time(
            lambda: pipeline.collide(state, newton_contacts),
            args.iterations,
            device,
        )
        count = int(newton_contacts.rigid_contact_count.numpy()[0])
        rows.append(
            (
                "Newton SDF hydroelastic",
                ms,
                count / args.worlds,
                f"sdf_max_resolution={args.sdf_resolution}",
            )
        )

    print(
        f"device {device}, {args.worlds} worlds, {args.iterations} iterations"
    )
    print(f"{'pipeline':<26}{'ms/collide':>12}{'faces/world':>14}  refinement")
    for name, ms, faces, note in rows:
        print(f"{name:<26}{ms:>12.3f}{faces:>14.1f}  {note}")
    if len(rows) == 2:
        ratio = rows[1][1] / rows[0][1]
        print(f"speedup over Newton: {ratio:.2f}x")
    assert np.isfinite([r[1] for r in rows]).all()


if __name__ == "__main__":
    main()
