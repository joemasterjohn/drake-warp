"""Time the Panda pick-and-place up to the pen resting in the cup.

Runs either `examples/panda_pick_place_hydroelastic.py` (DrakeWarp
volumetric hydroelastic contact, `SolverDrake`) or Newton's
`robot_panda_hydro` (SDF hydroelastic contact, MuJoCo solver) with the null
viewer, frame by frame, and stops once the pen rests inside the cup: within
2 cm of the cup axis, below the rim, and slower than 1 cm/s for 30
consecutive frames. Each frame is timed with the device synchronized, as the
example runs it (captured graph, IK included). A second pass of the same
frames runs without the graph and times collision detection and the solver
step separately, with a synchronization around each call.

Run each pipeline in its own process:

    uv run --extra examples python examples/benchmark_panda_pick_place.py \\
        --pipeline drake
    uv run --extra examples python examples/benchmark_panda_pick_place.py \\
        --pipeline newton
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

REST_SPEED = 0.01  # [m/s]
REST_FRAMES = 30
CUP_RADIUS_TOLERANCE = 0.02  # [m]
MAX_FRAMES = 900


class _Args:
    """The arguments both examples read from their parsers."""

    def __init__(self, world_count: int):
        self.scene = "pen"
        self.test = False
        self.world_count = world_count
        # Newton's example options, left at its defaults.
        self.deterministic = True
        self.deterministic_solver = False
        # DrakeWarp's example option.
        self.hide_surface = True


def _make_example(pipeline: str, world_count: int):
    if pipeline == "drake":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from panda_pick_place_hydroelastic import Example
    else:
        from newton.examples.robot.example_robot_panda_hydro import (
            Example,
        )
    return Example(ViewerNull(), _Args(world_count))


def _pen_rests_in_cup(example) -> bool:
    body_q = example.state_0.body_q.numpy()
    body_qd = example.state_0.body_qd.numpy()
    for world in range(example.world_count):
        offset = world * example.bodies_per_world
        pen = body_q[offset + example.object_body_local]
        cup = body_q[offset + example.cup_body_local]
        speed = float(
            np.linalg.norm(body_qd[offset + example.object_body_local, :3])
        )
        radial = float(np.linalg.norm(pen[:2] - cup[:2]))
        if (
            radial > CUP_RADIUS_TOLERANCE
            or pen[2] > cup[2] + 0.06
            or speed > REST_SPEED
        ):
            return False
    return True


def _run_until_rest(example):
    """Step until the pen rests in the cup; return per-frame wall times [s]."""
    frame_times = []
    rest = 0
    while len(frame_times) < MAX_FRAMES:
        wp.synchronize()
        start = time.perf_counter()
        example.step()
        wp.synchronize()
        frame_times.append(time.perf_counter() - start)
        rest = rest + 1 if _pen_rests_in_cup(example) else 0
        if rest >= REST_FRAMES:
            return frame_times, True
    return frame_times, False


class _Timer:
    """Wrap a bound method, accumulating its synchronized wall time."""

    def __init__(self, owner, name):
        self.total = 0.0
        self.calls = 0
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            wp.synchronize()
            start = time.perf_counter()
            result = original(*args, **kwargs)
            wp.synchronize()
            self.total += time.perf_counter() - start
            self.calls += 1
            return result

        setattr(owner, name, timed)


def _breakdown(pipeline: str, world_count: int, frames: int):
    """Collision and solver time per frame [ms] over `frames` uncaptured
    frames of a fresh example."""
    example = _make_example(pipeline, world_count)
    example.graph = None
    timers = {"solver": _Timer(example.solver, "step")}
    timers["collision"] = _Timer(example.collision_pipeline, "collide")
    if pipeline == "drake":
        timers["hydroelastic"] = _Timer(example.hydro, "collide")
    wp.synchronize()
    start = time.perf_counter()
    for _ in range(frames):
        example.step()
    wp.synchronize()
    total = time.perf_counter() - start
    return {
        name: 1e3 * t.total / frames for name, t in timers.items()
    }, 1e3 * total / frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pipeline", choices=("drake", "newton"), required=True
    )
    parser.add_argument("--world-count", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    wp.set_device(wp.get_device(args.device))

    example = _make_example(args.pipeline, args.world_count)
    frame_times, rested = _run_until_rest(example)
    frames = len(frame_times)
    times = np.asarray(frame_times)
    label = {
        "drake": "DrakeWarp hydroelastic + SolverDrake",
        "newton": "Newton SDF hydroelastic + MuJoCo",
    }
    device = wp.get_device()
    print(
        f"{label[args.pipeline]}, {args.world_count} world(s), device {device}"
    )
    if not rested:
        print(f"  the pen did not rest in the cup within {MAX_FRAMES} frames")
    simulated = frames * example.frame_dt
    print(f"  frames to rest in cup      {frames:6d}  ({simulated:.2f} s sim)")
    print(f"  wall time to rest in cup   {times.sum():8.2f} s")
    mean, median, worst = (
        1e3 * times.mean(),
        1e3 * np.median(times),
        1e3 * times.max(),
    )
    print(
        f"  ms per frame (graph)       {mean:8.2f} mean, {median:.2f} median, "
        f"{worst:.2f} max"
    )
    print(f"  substeps per frame         {example.sim_substeps}")
    del example
    breakdown, total = _breakdown(args.pipeline, args.world_count, frames)
    print(f"  ms per frame (uncaptured)  {total:8.2f} total, of which")
    for name, ms in breakdown.items():
        print(f"    {name:<24} {ms:8.2f}")


if __name__ == "__main__":
    main()
