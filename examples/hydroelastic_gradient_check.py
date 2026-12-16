"""Check a CPU hydroelastic impact gradient against centered differences."""

import newton
import numpy as np
import warp as wp

from drake_warp import DrakeParams, HydroelasticPipeline, SolverDrake


def main():
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverDrake.register_custom_attributes(builder)
    body = builder.add_body(
        xform=wp.transform((0, 0, 0.081), wp.quat_identity())
    )
    builder.add_shape_sphere(
        body,
        radius=0.1,
        custom_attributes={
            "drake:hydroelastic_modulus": 2e5,
            "drake:hydroelastic_resolution_hint": 0.05,
        },
    )
    builder.add_ground_plane()
    model = builder.finalize(device="cpu")
    pipeline = HydroelasticPipeline(model)
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    x, y = (model.state(requires_grad=True) for _ in range(2))
    contacts = pipeline.contacts(requires_grad=True)
    q = x.joint_q.numpy()
    height = float(q[2])

    def forward():
        solver.reset_runtime_state()
        newton.eval_fk(model, x.joint_q, x.joint_qd, x)
        pipeline.collide(x, contacts)
        solver.step(x, y, None, contacts, 0.002)

    with wp.Tape() as tape:
        forward()
    seed = np.zeros_like(y.joint_qd.numpy())
    seed[2] = 1
    tape.backward(grads={y.joint_qd: wp.array(seed, device="cpu")})
    slope = float(x.joint_q.grad.numpy()[2])
    print(f"Vertical rebound velocity derivative [1/s] = {slope:.6g}")
    assert slope < 0
    for eps in (0.0002, 0.0001, 0.00005):
        samples = []
        for sign in (-1, 1):
            q[2] = height + sign * eps
            x.joint_q.assign(q)
            forward()
            samples.append(float(y.joint_qd.numpy()[2]))
        expected = (samples[1] - samples[0]) / (2 * eps)
        print(f"Centered difference at {eps:g} m = {expected:.6g} /s")
        np.testing.assert_allclose(slope, expected, rtol=0.01)


if __name__ == "__main__":
    main()
