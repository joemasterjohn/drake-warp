# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Pick and place with a Franka Panda and Drake hydroelastic contact.

Newton's `robot_panda_hydro` example, with its SDF hydroelastic contacts
replaced by DrakeWarp's volumetric hydroelastic pipeline and its MuJoCo
solver by `SolverDrake`. The gripper pads, the table, the grasped object (a
pen capsule or a cube), and the cup are compliant primitives; the cup is a
bottom and four walls. The arm's links keep Newton's convex-hull point
contacts, which `newton.CollisionPipeline` produces for every pair the
hydroelastic pipeline does not own.

Success criteria:
- The arm lifts the object at least 15 cm and transports it above the cup.
- The pen stays within 20 degrees of horizontal until the grip loosens.
- The cup stays upright and ends up holding the object.

Run headlessly with:
    uv run --extra examples python examples/panda_pick_place_hydroelastic.py \\
        --viewer null --num-frames 720 --test [--scene cube] [--world-count 2]
"""

import copy
from enum import Enum

import newton
import newton.examples
import newton.ik as ik
import newton.utils
import numpy as np
import warp as wp

from drake_warp import (
    DrakeParams,
    HydroelasticConfig,
    HydroelasticPipeline,
    SolverDrake,
)


class SceneType(Enum):
    PEN = "pen"
    CUBE = "cube"


# Hydroelastic moduli E [Pa]. The pads and the grasped object are soft, the
# table and the cup stiffer.
PAD_MODULUS = 5.0e6
OBJECT_MODULUS = 5.0e6
TABLE_MODULUS = 2.0e7
CUP_MODULUS = 2.0e7
DISSIPATION = 10.0  # Hunt–Crossley dissipation d [s/m]
RESOLUTION_HINT = 0.004  # pen capsule mesh edge length [m]
POINT_CONTACT_GAP = 0.01  # Newton point-contact detection gap [m]
# Pen friction [-]: low enough that the loosened grip lets gravity swing the
# off-center pen down to vertical before it is lowered into the cup.
PEN_MU = 0.1

# Gripper pads: Newton's pad asset is a 0.04 x 0.02 x 0.06 m block whose
# inner face sits 0.005 m inside each finger, 0.045 m along it.
PAD_HALF = (0.02, 0.01, 0.03)
PAD_OFFSET = (0.0, -0.005, 0.045)
GRIPPER_PAD_OPACITY = 0.6

# The cup asset: 6 cm outer diameter, 8.46 cm tall, 6 mm walls. Modeled as a
# square cup with the same outer size.
CUP_HALF_WIDTH = 0.03
CUP_HALF_HEIGHT = 0.0423
CUP_WALL = 0.006
CUP_BOTTOM = 0.005
CUP_OPACITY = 0.5

SURFACE_COLOR = (0.9, 0.15, 0.1)


def quat_to_vec4(q: wp.quat) -> wp.vec4:
    return wp.vec4(q[0], q[1], q[2], q[3])


@wp.kernel
def broadcast_ik_solution_kernel(
    ik_solution: wp.array2d[wp.float32],
    joint_targets: wp.array2d[wp.float32],
    gripper_value: float,
):
    world_idx = wp.tid()
    for j in range(7):
        joint_targets[world_idx, j] = ik_solution[0, j]
    joint_targets[world_idx, 7] = gripper_value
    joint_targets[world_idx, 8] = gripper_value


def _hydro(modulus: float, hint: float | None = None) -> dict:
    attrs = {"drake:hydroelastic_modulus": modulus}
    if hint is not None:
        attrs["drake:hydroelastic_resolution_hint"] = hint
    return attrs


class Example:
    def __init__(self, viewer, args):
        self.scene = SceneType(args.scene)
        self.test_mode = args.test
        self.show_surface = not args.hide_surface
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.world_count = args.world_count
        self.viewer = viewer
        self.viewer.picking_enabled = False

        builder = newton.ModelBuilder()
        SolverDrake.register_custom_attributes(builder)
        builder.default_shape_cfg.mu_torsional = 0.0
        builder.default_shape_cfg.mu_rolling = 0.0
        # Detection gap of the arm's point contacts, as in Newton's example;
        # the hydroelastic shapes do not use it.
        builder.rigid_gap = POINT_CONTACT_GAP

        builder.add_urdf(
            newton.utils.download_asset("franka_emika_panda")
            / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform((-0.5, -0.5, 0.05), wp.quat_identity()),
            enable_self_collisions=False,
            parse_visuals_as_colliders=True,
            joint_damping_mode="passive",
        )

        def find_body(name):
            return next(
                i
                for i, lbl in enumerate(builder.body_label)
                if lbl.endswith(f"/{name}")
            )

        # Every link mesh becomes a convex hull for Newton's point contacts.
        builder.approximate_meshes(
            method="convex_hull",
            shape_indices=list(range(len(builder.shape_body))),
            keep_visual_shapes=True,
        )

        init_q = [
            -3.6802115e-03,
            2.3901723e-02,
            3.6804110e-03,
            -2.3683236e00,
            -1.2918962e-04,
            2.3922248e00,
            7.8549200e-01,
        ]
        builder.joint_q[:9] = [*init_q, 0.04, 0.04]
        builder.joint_target_q[:9] = builder.joint_q[:9]
        builder.joint_target_ke[:7] = [650.0] * 7
        builder.joint_target_ke[7:9] = [400.0] * 2
        builder.joint_target_kd[:7] = [100.0] * 7
        builder.joint_target_kd[7:9] = [20.0] * 2
        builder.joint_effort_limit[:7] = [80.0] * 7
        builder.joint_effort_limit[7:9] = [10.0] * 2
        builder.joint_armature[:7] = [0.1] * 7
        builder.joint_armature[7:9] = [0.5] * 2

        # Compliant gripper pads.
        for finger in ("fr3_leftfinger", "fr3_rightfinger"):
            builder.add_shape_box(
                body=find_body(finger),
                hx=PAD_HALF[0],
                hy=PAD_HALF[1],
                hz=PAD_HALF[2],
                xform=wp.transform(wp.vec3(*PAD_OFFSET), wp.quat_identity()),
                opacity=GRIPPER_PAD_OPACITY,
                custom_attributes=_hydro(PAD_MODULUS),
            )

        # Table.
        box_size = 0.05
        builder.add_shape_box(
            body=-1,
            hx=2.0 * box_size,
            hy=2.0 * box_size,
            hz=box_size,
            xform=wp.transform(
                wp.vec3(0.08, -0.5, box_size), wp.quat_identity()
            ),
            custom_attributes=_hydro(TABLE_MODULUS),
        )

        # Object to manipulate.
        if self.scene == SceneType.PEN:
            radius = 0.005
            length = 0.14
            self.object_pos = [0.0, -0.5, 2 * box_size + radius + 0.001]
            object_xform = wp.transform(
                wp.vec3(self.object_pos),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2),
            )
            self.object_body_local = builder.add_body(
                xform=object_xform, label="object"
            )
            pen_cfg = newton.ModelBuilder.ShapeConfig(
                mu=PEN_MU, mu_torsional=0.0, mu_rolling=0.0
            )
            builder.add_shape_capsule(
                body=self.object_body_local,
                radius=radius,
                half_height=length / 2,
                cfg=pen_cfg,
                custom_attributes=_hydro(OBJECT_MODULUS, RESOLUTION_HINT),
            )
            self.grasping_offset = [-0.03, 0.0, 0.13]
            self.place_offset = 0.01
        else:
            size = 0.04
            self.object_pos = [0.0, -0.5, 2 * box_size + 0.5 * size]
            object_xform = wp.transform(
                wp.vec3(self.object_pos), wp.quat_identity()
            )
            self.object_body_local = builder.add_body(
                xform=object_xform, label="object"
            )
            builder.add_shape_box(
                body=self.object_body_local,
                hx=size / 2,
                hy=size / 2,
                hz=size / 2,
                custom_attributes=_hydro(OBJECT_MODULUS),
            )
            self.grasping_offset = [0.03, 0.0, 0.14]
            self.place_offset = 0.0

        # Cup: a bottom slab and four walls on one body.
        self.cup_pos = [0.13, -0.5, box_size + 0.1]
        self.cup_body_local = builder.add_body(
            label="cup",
            xform=wp.transform(wp.vec3(self.cup_pos), wp.quat_identity()),
        )
        self._add_cup(builder, self.cup_body_local)

        self.model_single = copy.deepcopy(builder).finalize()
        self.bodies_per_world = builder.body_count

        scene = newton.ModelBuilder()
        SolverDrake.register_custom_attributes(scene)
        scene.replicate(builder, self.world_count)
        scene.add_ground_plane()
        self.model = scene.finalize()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )

        # Hydroelastic contacts for the compliant pairs, Newton point contacts
        # for everything else, in one buffer.
        self.hydro = HydroelasticPipeline(
            self.model,
            HydroelasticConfig(
                default_dissipation=DISSIPATION,
                output_contact_surface=self.show_surface,
            ),
        )
        point_contacts_per_world = 256
        contact_max = self.world_count * (
            self.hydro.max_contacts_per_world + point_contacts_per_world
        )
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="explicit",
            shape_pairs_filtered=self.hydro.remaining_shape_pairs(),
            rigid_contact_max=contact_max,
        )
        self.contacts = self.hydro.contacts(rigid_contact_max=contact_max)

        self.solver = SolverDrake(
            self.model,
            config=DrakeParams(
                contact_dissipation=DISSIPATION,
                max_rigid_contacts=self.hydro.max_contacts_per_world
                + point_contacts_per_world,
            ),
        )

        self.viewer.set_model(self.model)
        if hasattr(self.viewer, "renderer"):
            self.viewer.set_camera(wp.vec3(0.5, 0.0, 0.5), -15, -140)
            self.viewer.set_world_offsets(wp.vec3(1.0, 1.0, 0.0))

        self.state = self.model_single.state()
        newton.eval_fk(
            self.model_single,
            self.model.joint_q,
            self.model.joint_qd,
            self.state,
        )
        self.setup_ik()
        self.control = self.model.control()
        self.joint_target_shape = self.control.joint_target_q.reshape(
            (self.world_count, -1)
        ).shape
        self.joint_targets_2d = wp.zeros(
            self.joint_target_shape, dtype=wp.float32
        )

        self.object_max_z = (
            [self.object_pos[2]] * self.world_count if self.test_mode else None
        )

        self.capture()
        self.capture_ik()

    @staticmethod
    def _add_cup(builder, body):
        attrs = _hydro(CUP_MODULUS)
        w = CUP_HALF_WIDTH
        h = CUP_HALF_HEIGHT
        t = CUP_WALL
        builder.add_shape_box(
            body=body,
            hx=w,
            hy=w,
            hz=CUP_BOTTOM / 2,
            xform=wp.transform(
                wp.vec3(0.0, 0.0, -h + CUP_BOTTOM / 2), wp.quat_identity()
            ),
            opacity=CUP_OPACITY,
            custom_attributes=attrs,
        )
        for sx, sy, hx, hy in (
            (1.0, 0.0, t / 2, w),
            (-1.0, 0.0, t / 2, w),
            (0.0, 1.0, w - t, t / 2),
            (0.0, -1.0, w - t, t / 2),
        ):
            builder.add_shape_box(
                body=body,
                hx=hx,
                hy=hy,
                hz=h,
                xform=wp.transform(
                    wp.vec3(sx * (w - t / 2), sy * (w - t / 2), 0.0),
                    wp.quat_identity(),
                ),
                opacity=CUP_OPACITY,
                custom_attributes=attrs,
            )

    # -- control --------------------------------------------------------------

    def set_joint_targets(self):
        self.time_in_waypoint += self.frame_dt

        t = self.time_in_waypoint / self.waypoints[self.current_waypoint][1]
        next_waypoint = (self.current_waypoint + 1) % len(self.waypoints)
        target_position = (
            self.waypoints[self.current_waypoint][0] * (1 - t)
            + self.waypoints[next_waypoint][0] * t
        )
        target_angle_z = (
            self.waypoints[self.current_waypoint][-1] * (1 - t)
            + self.waypoints[next_waypoint][-1] * t
        )
        target_rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi)
        target_rotation = wp.mul(
            target_rotation,
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), target_angle_z),
        )

        self.pos_obj.set_target_positions(
            wp.array([target_position], dtype=wp.vec3)
        )
        self.rot_obj.set_target_rotations(
            wp.array([quat_to_vec4(target_rotation)], dtype=wp.vec4)
        )

        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(
                self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters
            )

        t_gripper = (
            self.waypoints[self.current_waypoint][2] * (1 - t)
            + self.waypoints[next_waypoint][2] * t
        )
        gripper_value = wp.clamp(0.06 * (1 - t_gripper), 0.0, 0.04)
        wp.launch(
            broadcast_ik_solution_kernel,
            dim=self.world_count,
            inputs=[self.joint_q_ik, self.joint_targets_2d, gripper_value],
        )
        wp.copy(self.control.joint_target_q, self.joint_targets_2d.flatten())

        if self.time_in_waypoint >= self.waypoints[self.current_waypoint][1]:
            self.current_waypoint = (self.current_waypoint + 1) % len(
                self.waypoints
            )
            self.time_in_waypoint = 0.0

    def setup_ik(self):
        self.ee_index = 10
        body_q_np = self.state.body_q.numpy()
        self.ee_tf = wp.transform(*body_q_np[self.ee_index])

        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.ee_index,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array(
                [wp.transform_get_translation(self.ee_tf)], dtype=wp.vec3
            ),
        )
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.ee_index,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array(
                [quat_to_vec4(wp.transform_get_rotation(self.ee_tf))],
                dtype=wp.vec4,
            ),
        )
        self.obj_joint_limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.model_single.joint_limit_lower,
            joint_limit_upper=self.model_single.joint_limit_upper,
        )
        self.joint_q_ik = wp.array(
            self.model_single.joint_q,
            shape=(1, self.model_single.joint_coord_count),
        )
        self.ik_iters = 24
        self.ik_solver = ik.IKSolver(
            model=self.model_single,
            n_problems=1,
            objectives=[self.pos_obj, self.rot_obj, self.obj_joint_limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.time_in_waypoint = 0.0
        self.current_waypoint = 0
        self.z_rest = 0.5
        grasping_pos = wp.vec3(self.object_pos) + wp.vec3(self.grasping_offset)
        resting_pos = wp.vec3([grasping_pos[0], grasping_pos[1], self.z_rest])
        grasp_pos = 1.0
        no_grasp_pos = 0.0
        rot_hand = 0.0
        self.waypoints = [
            [resting_pos, 1.0, no_grasp_pos, rot_hand],
            [grasping_pos, 1.0, no_grasp_pos, rot_hand],
        ]
        self.first_lift_start = sum(w[1] for w in self.waypoints)
        self.waypoints.extend(
            [
                [grasping_pos, 1.0, grasp_pos, rot_hand],
                [resting_pos, 1.0, grasp_pos, rot_hand],
            ]
        )
        self.first_release_start = sum(w[1] for w in self.waypoints)

        loose_pos = 0.69
        cup_pos_higher = wp.vec3(
            [self.cup_pos[0] + self.place_offset, self.cup_pos[1], self.z_rest]
        )
        cup_pos_lower = wp.vec3(
            [
                self.cup_pos[0] + self.place_offset,
                self.cup_pos[1],
                self.z_rest - 0.1,
            ]
        )
        self.waypoints.extend(
            [
                [cup_pos_higher, 2.0, grasp_pos, rot_hand],
                [cup_pos_higher, 0.5, loose_pos, rot_hand],
                [cup_pos_higher, 1.0, grasp_pos, rot_hand],
                [cup_pos_lower, 1.0, grasp_pos, rot_hand],
                [cup_pos_lower, 1.0, no_grasp_pos, rot_hand],
            ]
        )

    # -- simulation ---------------------------------------------------------

    def capture_ik(self):
        self.graph_ik = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.ik_solver.step(
                    self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters
                )
            self.graph_ik = capture.graph

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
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
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.hydro.collide(self.state_0, self.contacts, append=True)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        self.set_joint_targets()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        if self.show_surface:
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

    def test_post_step(self):
        body_q = self.state_0.body_q.numpy()
        check_pen_grip = (
            self.scene == SceneType.PEN
            and self.first_lift_start
            <= self.sim_time
            < self.first_release_start
        )
        max_axis_z = np.sin(np.deg2rad(20.0))
        for world_idx in range(self.world_count):
            object_body_idx = (
                world_idx * self.bodies_per_world + self.object_body_local
            )
            object_pose = body_q[object_body_idx]
            self.object_max_z[world_idx] = max(
                self.object_max_z[world_idx], float(object_pose[2])
            )
            if check_pen_grip:
                qx, qy = object_pose[3:5]
                pen_axis_z = abs(1.0 - 2.0 * (qx**2 + qy**2))
                if pen_axis_z >= max_axis_z:
                    raise ValueError(
                        f"World {world_idx}: pen rotated before the grip "
                        f"loosened, t={self.sim_time:.3f}, "
                        f"axis z={pen_axis_z:.3f}"
                    )

    def test_final(self):
        initial_z = self.object_pos[2]
        for world_idx in range(self.world_count):
            max_lift = self.object_max_z[world_idx] - initial_z
            if max_lift <= 0.15:
                raise ValueError(
                    f"World {world_idx}: object lifted only {max_lift:.3f} m"
                )
        body_q = self.state_0.body_q.numpy()
        for world_idx in range(self.world_count):
            offset = world_idx * self.bodies_per_world
            object_position = body_q[offset + self.object_body_local][:3]
            cup_pose = body_q[offset + self.cup_body_local]
            cup_up_z = 1.0 - 2.0 * (cup_pose[3] ** 2 + cup_pose[4] ** 2)
            horizontal = float(
                np.linalg.norm(object_position[:2] - cup_pose[:2])
            )
            if cup_up_z <= 0.95:
                raise ValueError(
                    f"World {world_idx}: cup fell over, up_z={cup_up_z:.3f}"
                )
            if horizontal >= 0.02 or object_position[2] <= cup_pose[2] - 0.05:
                raise ValueError(
                    f"World {world_idx}: object not in the cup, offset "
                    f"{horizontal:.3f} m, z={object_position[2]:.3f}"
                )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(num_frames=720)
        parser.add_argument(
            "--scene",
            type=str,
            choices=[scene.value for scene in SceneType],
            default=SceneType.PEN.value,
            help="Scene type to load (pen, cube)",
        )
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
