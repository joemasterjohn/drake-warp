"""Time DrakeWarp's hydroelastic contact against Newton's SDF hydroelastic.

Builds the same scene twice, once with `drake:hydroelastic_*` attributes for
`HydroelasticPipeline` and once with Newton's `is_hydroelastic` SDF shapes
for `newton.CollisionPipeline`, replicates it over `--worlds` worlds, and
times one collision pass of each at a fixed pose, after warmup, with the
device synchronized. Both outputs are per-face contacts, so the contact
counts per world measure the refinement each setting produced. Newton's SDF
pipeline needs CUDA.

    uv run python examples/benchmark_hydroelastic.py --worlds 1 4 16 32 \\
        --hint 0.01 --sdf-resolution 64
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.geometry import HydroelasticSDF

from drake_warp import HydroelasticConfig, HydroelasticPipeline, SolverDrake

WARMUP = 5
BATCHES = 5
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


def _world(
    use_drake: bool,
    hint: float,
    sdf_resolution: int,
    objects: int,
    rigid_slabs: bool = False,
):
    """Repeat the original three-object fixture, truncating the last group."""
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    if use_drake:
        cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5)
        shape_attrs = {
            "drake:hydroelastic_modulus": MODULUS,
            "drake:hydroelastic_resolution_hint": hint,
        }
        slab_attrs = (
            {"drake:hydroelastic_rigid": True}
            if rigid_slabs
            else {"drake:hydroelastic_modulus": MODULUS}
        )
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
    for first in range(0, objects, 3):
        x = float(first // 3)
        builder.add_shape_box(
            -1,
            hx=SLAB_HALF[0],
            hy=SLAB_HALF[1],
            hz=SLAB_HALF[2],
            xform=wp.transform(
                wp.vec3(x, 0.0, SLAB_HALF[2]), wp.quat_identity()
            ),
            cfg=cfg,
            custom_attributes=slab_attrs,
        )
        tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        _place(
            builder,
            "sphere",
            (x - 0.15, 0.0, top + SPHERE_RADIUS - PENETRATION),
            wp.quat_identity(),
            shape_attrs,
            cfg,
        )
        if first + 1 >= objects:
            break
        _place(
            builder,
            "box",
            (x, 0.0, top + BOX_HALF - PENETRATION),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4),
            shape_attrs,
            cfg,
        )
        if first + 2 >= objects:
            break
        _place(
            builder,
            "capsule",
            (x + 0.15, 0.0, top + CAPSULE_RADIUS + 0.04 - PENETRATION),
            tilt,
            shape_attrs,
            cfg,
        )
    return builder


def _time(fn, iterations: int, device) -> list[float]:
    """Return synchronized batch means [ms/collide] after warmup."""
    for _ in range(WARMUP):
        fn()
    samples = []
    for _ in range(BATCHES):
        wp.synchronize_device(device)
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        wp.synchronize_device(device)
        samples.append(1.0e3 * (time.perf_counter() - start) / iterations)
    return samples


def _record(pipeline, samples, contacts, objects, worlds):
    count = int(contacts.rigid_contact_count.numpy()[0])
    if not 0 < count <= len(contacts.rigid_contact_shape0):
        raise ValueError(f"Invalid contact count {count}")
    pairs = np.column_stack(
        [
            contacts.rigid_contact_shape0.numpy()[:count],
            contacts.rigid_contact_shape1.numpy()[:count],
        ]
    )
    pairs.sort(axis=1)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    if len(unique) != objects * worlds:
        raise ValueError(
            f"Expected {objects * worlds} touching pairs, got {len(unique)}"
        )
    histogram = np.column_stack([unique, counts]).astype("<i8")
    return dict(
        pipeline=pipeline,
        objects=objects,
        worlds=worlds,
        faces=count,
        pairs=len(unique),
        histogram_sha256=hashlib.sha256(histogram.tobytes()).hexdigest(),
        ms=float(np.median(samples)),
        batch_ms_per_collide=samples,
    )


def _case(args, device, objects, worlds):
    rows = []

    scene = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(scene)
    scene.replicate(
        _world(True, args.hint, args.sdf_resolution, objects, args.rigid_slabs),
        worlds,
    )
    model = scene.finalize(device=device)
    hydro = HydroelasticPipeline(model, HydroelasticConfig())
    contacts = hydro.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    samples = _time(
        lambda: hydro.collide(state, contacts), args.iterations, device
    )
    count = int(contacts.rigid_contact_count.numpy()[0])
    if (
        hydro.pair_data.active_count.numpy()[0] > hydro.active_capacity
        or hydro.candidates.count.numpy()[0] > hydro.candidate_capacity
    ):
        raise ValueError("Hydroelastic candidate buffer overflow")
    rows.append(_record("DrakeWarp", samples, contacts, objects, worlds))

    if not args.skip_newton and not args.rigid_slabs and device.is_cuda:
        scene = newton.ModelBuilder()
        scene.replicate(
            _world(False, args.hint, args.sdf_resolution, objects), worlds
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
        samples = _time(
            lambda: pipeline.collide(state, newton_contacts),
            args.iterations,
            device,
        )
        rows.append(
            _record("Newton SDF", samples, newton_contacts, objects, worlds)
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worlds", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
        help="Collision calls per timed batch (default: 20).",
    )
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
    parser.add_argument(
        "--objects",
        type=int,
        nargs="+",
        default=[3],
        help="Moving objects per world (one slab per group of three).",
    )
    parser.add_argument(
        "--rigid-slabs",
        action="store_true",
        help="Use finite rigid slabs (DrakeWarp only).",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    for values in (args.objects, args.worlds):
        if min(values) < 1 or len(values) != len(set(values)):
            parser.error("Sweep sizes must be positive and unique.")
    if len(args.objects) > 1 and len(args.worlds) > 1:
        parser.error("Sweep only one axis at a time.")
    if args.iterations < 1:
        parser.error("--iterations must be positive.")
    device = wp.get_device(args.device)
    settings = dict(
        device=device.alias,
        hardware=device.name,
        hint=args.hint,
        sdf_resolution=args.sdf_resolution,
        iterations=args.iterations,
        warmup=WARMUP,
        batches=BATCHES,
        statistic="median of batch means",
        newton=device.is_cuda and not args.skip_newton and not args.rigid_slabs,
        rigid_slabs=args.rigid_slabs,
        worlds=args.worlds,
        objects=args.objects,
    )
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline is not None and baseline["settings"] != settings:
        parser.error("Baseline settings differ from this run.")
    rows = []
    for worlds in args.worlds:
        for objects in args.objects:
            rows.extend(_case(args, device, objects, worlds))
    if baseline is not None:
        for old, new in zip(baseline["rows"], rows, strict=True):
            if any(
                old[k] != v
                for k, v in new.items()
                if k not in ("ms", "batch_ms_per_collide")
            ):
                raise ValueError(
                    f"Workload changed for {new['pipeline']} at "
                    f"{new['objects']} objects x {new['worlds']} worlds"
                )
    for i, row in enumerate(rows):
        report = (
            f"{row['pipeline']} {row['objects']} objects/world "
            f"x {row['worlds']} worlds, "
            f"{row['pairs']} pairs, {row['faces']} faces, "
            f"{row['ms']:.3f} median ms/collide"
        )
        if baseline is not None:
            speedup = baseline["rows"][i]["ms"] / row["ms"]
            report += f", {speedup:.2f}x baseline/current"
        print(report)
    if args.output:
        with args.output.open("x") as stream:
            json.dump(dict(settings=settings, rows=rows), stream, indent=2)


if __name__ == "__main__":
    main()
