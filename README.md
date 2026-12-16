# DrakeWarp

> 🚧 🛑 **WARNING: UNDER ACTIVE DEVELOPMENT** 🛑 🚧
>
> DrakeWarp has yet to make a release. The API, solver defaults, supported
> features, and simulated physics may change between commits without notice
> or a deprecation period. Expect rough edges, and pin a commit if you depend
> on it.

DrakeWarp is a rigid-body solver for [Newton](https://github.com/newton-physics/newton). It implements a solver for the
[Irrotational Contact Fields](https://arxiv.org/abs/2312.03908) (ICF) model, much in the spirit of the contact solvers found in
[Drake](https://drake.mit.edu), but written in
[Warp](https://nvidia.github.io/warp/stable/).

## Installation

DrakeWarp needs Python 3.11 to 3.13, Warp 1.19, and Newton 1.9. A CUDA GPU
is optional.

With [uv](https://docs.astral.sh/uv/), from a clone of this repository:

```sh
uv sync
```

Add `--extra examples` to install the example dependencies.

## Examples

Install the example dependencies once with `uv sync --extra examples`.
Add `--viewer null --test` to run headless, and `--help` to list the options.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="examples/clutter.py">
        <img width="420" src="docs/images/examples/clutter.jpg" alt="Clutter">
      </a>
    </td>
    <td align="center" width="50%">
      <a href="examples/stewart_platform.py">
        <img width="420" src="docs/images/examples/stewart_platform.jpg" alt="Stewart platform">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>Clutter.</b> Forty spheres and cubes fall into a bin.<br>
      <code>uv run --extra examples python examples/clutter.py</code>
    </td>
    <td align="center" width="50%">
      <b>Stewart platform.</b> Six loop-closed legs tilt a plate to slide a block to a target.<br>
      <code>uv run --extra examples python examples/stewart_platform.py</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="examples/strandbeest.py">
        <img width="420" src="docs/images/examples/strandbeest.jpg" alt="Strandbeest">
      </a>
    </td>
    <td align="center" width="50%">
      <a href="examples/nut_bolt_assembly.py">
        <img width="420" src="docs/images/examples/nut_bolt_assembly.jpg" alt="Nut and bolt assembly">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>Strandbeest.</b> Theo Jansen's linkage walks downhill on 36 ball closures with no motor.<br>
      <code>uv run --extra examples python examples/strandbeest.py</code>
    </td>
    <td align="center" width="50%">
      <b>Nut and bolt assembly.</b> A Franka FR3 threads a nut onto a bolt using SDF thread contact.<br>
      <code>uv run --extra examples python examples/nut_bolt_assembly.py</code>
    </td>
  </tr>
</table>

The nut and bolt example downloads the robot and part meshes on first run.
`examples/newton_example_shim.py` runs any bundled Newton example with this
solver, for instance:

```sh
uv run --extra examples python examples/newton_example_shim.py robot_anymal_d
```

## Simulation Example

This is a simple example that drops a sphere onto a ground plane. See the
[Newton tutorial](https://newton-physics.github.io/newton/stable/tutorials/00_introduction.html)
for more details on model construction.

```python
import newton
import warp as wp
from drake_warp import DrakeParams, SolverDrake

builder = newton.ModelBuilder()
body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
builder.add_shape_sphere(body, radius=0.1)
builder.add_ground_plane()
model = builder.finalize()
solver = SolverDrake(model, config=DrakeParams(contact_dissipation=50.0))
pipeline = newton.CollisionPipeline(model)
contacts = pipeline.contacts()
state_in, state_out = model.state(), model.state()
control = model.control()
newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

dt = 1.0 / 240.0
for _ in range(240):
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, control, contacts, dt)
    state_in, state_out = state_out, state_in
```

The public API is `SolverDrake`, `DrakeParams`, and `SolveStatus`. Their
docstrings are the reference for inputs, reset, model-change notifications,
graph capture, and result lifetimes.

## Model details

DrakeWarp follows the lagged ICF formulation of Castro, Han, and Masterjohn
[[1]](#references), which is the method behind Drake's ICF solver [[2]](#references).

Each step solves a strictly convex problem for the next-step generalized velocities.

- **Contact.** Compliant Hunt–Crossley normal force with regularized Coulomb
  friction and distinct static and dynamic coefficients blended by a 
  Stribeck-like curve. Contacts come from Newton's collision pipeline or
  from DrakeWarp's hydroelastic pipeline (below).
- **Joints.** Effort-limited PD drives, implicit viscous damping, dry
  friction, passive springs, and one-sided position and velocity limits.
- **Couplings.** Mimic couplers between joint coordinates and fixed tendons
  with passive damping.
- **Constraints.** Ball, weld, hinge, universal, and distance constraints
  between two bodies.


The implementation departs from Drake's ICF in a few deliberate ways, listed
in [AGENTS.md](AGENTS.md#deliberate-differences-from-drake-icf).

### Hydroelastic contact

`HydroelasticPipeline` computes contact surfaces between compliant pressure
fields, or clips a rigid surface against a compliant pressure field. Each
polygon contributes a contact at its area centroid with input-state elastic
normal force `fn0 = A_e p₀` [N], where A_e is face area [m²] and p₀ is pressure at the
centroid [Pa]. With both pressure gradients expressed in the same frame,
project each along the normal pointing into its own body to obtain g_M
and g_N [Pa/m]. Their reciprocals add, 1/g = 1/g_M + 1/g_N. A rigid
partner contributes zero to this sum. Drake's discrete contact pair uses
stiffness k_s = A_e g [N/m] and signed separation φ₀ = −p₀/g [m].
The solver then computes the step impulse from this contact pair.
See [Drake's discrete hydroelastic assembly](https://github.com/RobotLocomotion/drake/blob/91abc4c9fe/multibody/plant/discrete_update_manager.cc#L915-L930).

Supported compliant geometries are boxes,
spheres, ellipsoids, cylinders, capsules, meshes, convex hulls and half-spaces.

Set `drake:hydroelastic_modulus` [Pa] on a compliant shape. Supply a positive
`drake:hydroelastic_slab_thickness` [m] for a compliant plane. Its pressure
at depth z is E z / thickness. A triangle asset uses its convex hull for
compliance. For a nonconvex tetrahedral asset, pass
`drake_warp.hydroelastic.HydroelasticMesh(volume)` to `add_shape_mesh`,
where `volume` is a Newton TetMesh with positive-volume tetrahedra and
interior vertices. At zero margin, boundary vertices have zero pressure
and interior pressures are proportional to distance from the boundary,
normalized to peak at the hydroelastic modulus. The rigid representation
of an ordinary triangle mesh retains its authored faces and winding.

A plane without a modulus is rigid. Set `drake:hydroelastic_rigid=True` to
use a finite rigid surface in surface-only mode. In
`HydroelasticConfig(with_fallback=True)`, finite primitives and triangle
meshes without a modulus act as rigid surfaces by default. Newton produces
point contacts for remaining eligible pairs, including rigid–rigid pairs and
compliant planes paired with compliant volumes. A single call fills one
shared buffer. As in Drake, two half-spaces have no finite contact patch.
See [Drake's shape representations](https://github.com/RobotLocomotion/drake/blob/91abc4c9fe/geometry/proximity/hydroelastic_internal.cc)
and [contact dispatch](https://github.com/RobotLocomotion/drake/blob/91abc4c9fe/geometry/proximity/hydroelastic_calculator.h).

```python
from drake_warp import DrakeParams, HydroelasticPipeline, SolverDrake

SolverDrake.register_custom_attributes(builder)
builder.add_shape_sphere(
    body, radius=0.05,
    custom_attributes={
        "drake:hydroelastic_modulus": 1.0e6,
        "drake:hydroelastic_resolution_hint": 0.01,
    },
)
model = builder.finalize()

hydro = HydroelasticPipeline(model)
contacts = hydro.contacts()
solver = SolverDrake(
    model, config=DrakeParams(max_rigid_contacts=hydro.max_contacts_per_world)
)
hydro.collide(state_in, contacts)
solver.step(state_in, state_out, control, contacts, dt)
```

The surfaces are computed on the device and the whole `collide` can be
captured in a CUDA graph. `HydroelasticConfig(output_contact_surface=True)`
records every polygon for display; see `examples/hydroelastic_primitives.py`,
`examples/panda_pick_place_hydroelastic.py`, and
`examples/benchmark_hydroelastic.py` for a timing comparison against
Newton's SDF hydroelastic contacts.

## Model attributes

DrakeWarp reads Newton's generic model, state, and control fields as inputs. 
Custom attributes use the `drake` namespace. Call
`SolverDrake.register_custom_attributes(builder)` before authoring a model
to declare them.

Solver-wide defaults and tolerances live in
`DrakeParams`.


**Per shape**, read when `DrakeParams(use_shape_materials=True)`:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:contact_dissipation` | -1 (use `DrakeParams`) | Hunt–Crossley dissipation [s/m] |
| `drake:friction_dynamic` | -1 (use `DrakeParams`) | Dynamic friction coefficient [-] |

**Per shape**, read by `HydroelasticPipeline`:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:hydroelastic_modulus` | -1 (not hydroelastic) | Hydroelastic modulus [Pa] |
| `drake:hydroelastic_resolution_hint` | -1 (the radius) | Mesh edge length for curved primitives [m] |
| `drake:hydroelastic_rigid` | false | Build a finite rigid surface in surface-only mode |
| `drake:hydroelastic_slab_thickness` | -1 (unset) | Required thickness for compliant half-space [m] |
| `drake:hydroelastic_margin` | 0 | Hydroelastic margin [m] |
| `drake:hydroelastic_tessellation_strategy` | 0 | Sphere or ellipsoid interior: 0 single vertex, 1 dense |

**Per fixed tendon**, one row per tendon added with `builder.add_custom_values`:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:fixed_tendon_damping` | 0 | Passive damping on tendon velocity |
| `drake:fixed_tendon_target_ke` | 0 | Drive stiffness |
| `drake:fixed_tendon_target_kd` | 0 | Drive damping |
| `drake:fixed_tendon_effort_limit` | +inf | Drive force limit |
| `drake:fixed_tendon_target_pos` | 0 | Target tendon length (on `Control`, as `control.drake.fixed_tendon_target_pos`) |
| `drake:fixed_tendon_target_vel` | 0 | Target tendon velocity (on `Control`) |

**Per tendon joint entry**, one row for each joint a tendon spans:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:fixed_tendon_joint_tendon` | -1 | Tendon this entry belongs to |
| `drake:fixed_tendon_joint` | -1 | Joint this entry spans |
| `drake:fixed_tendon_joint_coef` | 0 | Coefficient of the joint in the tendon length |

Newton's `shape_material_kd` is ignored in favor of `drake:contact_dissipation`. The one additional attribute read
outside the `drake` namespace is `mujoco:gravcomp`, for per-body gravity
compensation.

## Sharp bits


**Models**

- Every body needs a joint path to the world. A floating body needs an
  explicit free joint (`add_joint_free`).
- Multiple worlds must be equal, contiguous replicas with identical
  topology. Build one world in a `ModelBuilder` and use `replicate`.
- A connected tree is entirely dynamic or entirely kinematic. A kinematic
  body hanging off a dynamic parent is rejected.
- Loop-closing joints must be the trailing joints of their articulation and
  of type FIXED (weld), REVOLUTE (hinge), BALL, D6 universal, or DISTANCE.
  They carry no friction, stiffness, or limits.
- Tendons are fixed tendons only: a tendon length is a weighted sum of joint
  coordinates, authored with the `drake:fixed_tendon_*` attributes. Newton's
  spatial tendons routed through sites, pulleys, or wrapping geometry are
  not modeled.
- Position limits, velocity limits, dry friction, and springs act only on
  PRISMATIC, REVOLUTE, and D6 degrees of freedom. Nonzero values on FREE,
  BALL, or DISTANCE joints are rejected, as are Newton's deprecated sparse
  mimics (`add_constraint_mimic`). Particles and proxy bodies are
  unsupported.

**Contact**

- The solver only uses the `Contacts` produced by
  `newton.CollisionPipeline` or `HydroelasticPipeline` at the input state,
  or `None` to disable contact for a step. Body-pair contact reduction in
  Newton's pipeline is not supported.
- For mixed point and hydroelastic contact, use
  `HydroelasticConfig(with_fallback=True)`. For a caller-owned Newton
  collision pipeline, use the surface-only mode, pass
  `remaining_shape_pairs()` to its explicit broad phase, then append the
  hydroelastic rows with `collide(..., append=True)`.
- The per-world contact budget is fixed at construction
  (`DrakeParams.max_rigid_contacts`, default from Newton's estimate).
  Contacts beyond it are dropped with a device-side warning. Large scenes with 
  many worlds may need a smaller explicit budget.

**Lifecycle**

- Topology, world layout, and array identities are fixed per solver.
  Material and parameter arrays may be edited in place; call
  `notify_model_changed` with the matching `ModelFlags` so the solver
  revalidates and refreshes derived data. Changing topology or replacing an
  array needs a new solver.
- After writing a state from outside, call
  `reset(state, flags=StateFlags.NONE)` and then `newton.eval_fk` before the
  next step, so the velocity warm start and pose history are discarded.
- Rewriting a root joint's `joint_X_p` between steps is read as prescribed
  motion of that base. Call `reset` after a teleport so the jump is not
  turned into one step of large velocity.
- A failed solve does not raise. Check `solver.last_solve_result.ls_status`
  against `SolveStatus`. Result arrays borrow solver storage and are
  overwritten by the next step or graph replay.
- The whole step is graph-capturable. The time step used during capture is
  baked into the graph, and notifications that need a host-side refresh
  raise inside a capture.

**Numerics**

- Device arrays are float32 throughout. Reverse-mode differentiation is not
  supported; a state with `requires_grad` is rejected.
- Each world's Hessian is dense, so cost per Newton iteration grows with the
  cube of the degrees of freedom in one world. Hundreds of DOFs per world is
  the practical range.

## Development

```sh
uv run pytest tests -q
uv run ruff check drake_warp tests examples
uv run ruff format --check drake_warp tests examples
```

Tests run on the CPU and on every CUDA device present. Set
`CUDA_VISIBLE_DEVICES=""` for a CPU-only run. [AGENTS.md](AGENTS.md) is the
contributor guide: code layout, notation, the constraint contract, and Warp
invariants.

## References

1. A. Castro, X. Han, and J. Masterjohn. *Irrotational Contact Fields.*
   arXiv:2312.03908, 2023. <https://arxiv.org/abs/2312.03908>
2. R. Tedrake and the Drake Development Team. *Drake: Model-based design and
   verification for robotics.* 2019. <https://drake.mit.edu>
3. Newton Physics. *Newton: a GPU-accelerated physics simulation engine.*
   <https://github.com/newton-physics/newton>
4. NVIDIA. *Warp: a Python framework for high-performance simulation and
   graphics code.* <https://github.com/NVIDIA/warp>

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE); DrakeWarp includes
modified portions of Newton and Warp.
