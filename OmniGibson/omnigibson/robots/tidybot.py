import math
import os
from functools import cached_property

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.robots.holonomic_base_robot import HolonomicBaseRobot
from omnigibson.robots.manipulation_robot import GraspingPoint, ManipulationRobot
from omnigibson.robots.mobile_manipulation_robot import MobileManipulationRobot
from omnigibson.controllers import HolonomicBaseJointController, MultiFingerGripperController
from omnigibson.utils.asset_utils import get_dataset_path
from omnigibson.utils.geometry_utils import wrap_angle
from omnigibson.utils.python_utils import classproperty

# Kinova Gen3 retract pose (matches the TidyBot++ driver / IsaacLab TIDYBOT_2F85_CFG)
_GEN3_RETRACT = [0.0, -0.349, 3.1416, -2.36, 0.0, -1.13, 1.574]

# Chassis ride height on its (unmodeled) casters. tidybot2/base_controller.py wheel radius = 0.0508 m.
_CASTER_LIFT = 0.0508


class _ArmAliasedDict(dict):
    """
    Arm-keyed lookup that also answers to MoMaGen's bimanual arm names.

    MoMaGen's data-generation core indexes robot dicts with "left"/"right"
    (R1's arm names). TidyBot has a single arm named "0"; resolving the
    bimanual names to it lets that core run unmodified (the phantom-arm
    scheme). Sites where left/right must genuinely diverge are guarded in
    momagen itself (see momagen/datagen/waypoint.py).
    """

    def __missing__(self, key):
        if key in ("left", "right", "default"):
            return self["0"]
        raise KeyError(key)

    def __contains__(self, key):
        # `__missing__` only covers item access (d[key]); membership tests (`key in d`)
        # bypass it, so the bimanual aliases would read as absent. MoMaGen's reachability
        # check filters eef targets with `eef in robot.eef_link_names`, which would then
        # drop every "left"/"right" target -> empty IK target -> StopIteration. Mirror the
        # alias here so membership matches item access.
        return dict.__contains__(self, key) or (
            key in ("left", "right", "default") and dict.__contains__(self, "0")
        )


class _ControllerAliasedDict(dict):
    """Same idea as _ArmAliasedDict, for controller-name-keyed lookups."""

    def __missing__(self, key):
        if key in ("arm_left", "arm_right"):
            return self["arm_0"]
        if key in ("gripper_left", "gripper_right"):
            return self["gripper_0"]
        raise KeyError(key)

    def __contains__(self, key):
        return (
            dict.__contains__(self, key)
            or (key in ("arm_left", "arm_right") and dict.__contains__(self, "arm_0"))
            or (key in ("gripper_left", "gripper_right") and dict.__contains__(self, "gripper_0"))
        )


def _normalize_arm(arm):
    return "0" if arm in ("left", "right", "default") else arm


class TidyBot(HolonomicBaseRobot, MobileManipulationRobot):
    """
    TidyBot++ (Wu et al., CoRL 2024): single-arm holonomic mobile manipulator.
    Holonomic powered-caster base + 7-DOF Kinova Gen3 + Robotiq Hand-E.

    The Hand-E is a simple parallel gripper with two independent prismatic
    finger joints (hande_left_finger_joint, hande_right_finger_joint).
    No closed-loop linkage — fully compatible with OmniGibson/PhysX.
    """

    def __init__(
        self,
        # Shared kwargs in hierarchy
        name,
        relative_prim_path=None,
        scale=None,
        visible=True,
        visual_only=False,
        self_collisions=True,
        link_physics_materials=None,
        load_config=None,
        # Unique to USDObject hierarchy
        abilities=None,
        # Unique to ControllableObject hierarchy
        control_freq=None,
        controller_config=None,
        action_type="continuous",
        action_normalize=True,
        reset_joint_pos=None,
        # Unique to BaseRobot
        obs_modalities=("rgb", "proprio"),
        include_sensor_names=None,
        exclude_sensor_names=None,
        proprio_obs="default",
        sensor_config=None,
        # Unique to ManipulationRobot
        grasping_mode="physical",
        disable_grasp_handling=False,
        finger_static_friction=None,
        finger_dynamic_friction=None,
        # Unique to MobileManipulationRobot
        default_reset_mode="untuck",
        **kwargs,
    ):
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            scale=scale,
            visible=visible,
            visual_only=visual_only,
            self_collisions=self_collisions,
            link_physics_materials=link_physics_materials,
            load_config=load_config,
            abilities=abilities,
            control_freq=control_freq,
            controller_config=controller_config,
            action_type=action_type,
            action_normalize=action_normalize,
            reset_joint_pos=reset_joint_pos,
            obs_modalities=obs_modalities,
            include_sensor_names=include_sensor_names,
            exclude_sensor_names=exclude_sensor_names,
            proprio_obs=proprio_obs,
            sensor_config=sensor_config,
            grasping_mode=grasping_mode,
            disable_grasp_handling=disable_grasp_handling,
            finger_static_friction=finger_static_friction,
            finger_dynamic_friction=finger_dynamic_friction,
            default_reset_mode=default_reset_mode,
            **kwargs,
        )

    # Chassis link; distinct from root_link_name ("base_footprint_x", first of the
    # six virtual joints injected by the importer's use_holonomic_joints.
    @property
    def base_footprint_link_name(self):
        return "base"

    @property
    def discrete_action_list(self):
        raise NotImplementedError()

    def _create_discrete_action_space(self):
        raise ValueError("TidyBot does not support discrete actions!")

    @property
    def _raw_controller_order(self):
        controllers = ["base"]
        for arm in self.arm_names:
            controllers += [f"arm_{arm}", f"gripper_{arm}"]
        return controllers

    @property
    def _default_controllers(self):
        controllers = super()._default_controllers
        controllers["base"] = "HolonomicBaseJointController"
        for arm in self.arm_names:
            # Absolute-position JointController (not IK): MoMaGen's motion-plan replay
            # converts CuRobo joint trajectories to actions via q_to_action, and its
            # target_pose_to_action solves a Jacobian QP for joint targets — both assume
            # the arm command space is joint positions (same setup as R1/Tiago).
            controllers["arm_{}".format(arm)] = "JointController"
            controllers["gripper_{}".format(arm)] = "MultiFingerGripperController"
        return controllers

    @property
    def tucked_default_joint_pos(self):
        # No tuck distinct from retract on this robot
        return self.untucked_default_joint_pos

    @property
    def untucked_default_joint_pos(self):
        pos = th.zeros(self.n_dof)
        # Keep the current joint positions for the base joints
        pos[self.base_idx] = self.get_joint_positions()[self.base_idx]
        for arm in self.arm_names:
            pos[self.arm_control_idx[arm]] = th.tensor(_GEN3_RETRACT)
            pos[self.gripper_control_idx[arm]] = th.tensor([0.025, 0.025])  # open gripper (max stroke 25mm)
        return pos

    @cached_property
    def floor_touching_base_link_names(self):
        # Casters are not modeled; the chassis collision rests on the floor.
        return ["base"]

    # --- TRUE 3-DOF planar base -------------------------------------------------------------------
    # OmniGibson models every holonomic base as a free-floating 6-DOF body (x,y,z,rx,ry,rz) that
    # settles onto the floor under gravity. TidyBot's base only moves in x, y, yaw -- z/pitch/roll are
    # NOT real DOFs. They're made FIXED joints in the USD (the z one carries the +0.0508 m caster lift,
    # see jc_make_3dof_base.py), so the chassis rides rigidly on its casters with NO per-step command.
    # The three methods below adapt HolonomicBaseRobot's 6-DOF bookkeeping to the genuine 3-DOF base;
    # all the name-based index properties (base_control_idx, arm/gripper idx) auto-correct because
    # EntityPrim.joints excludes fixed joints.

    @cached_property
    def base_idx(self):
        # Only x, y, yaw are DOFs now; address them by their actual DOF indices (z/rx/ry are gone).
        return th.tensor([int(self.joints[f"base_footprint_{c}_joint"].dof_indices[0]) for c in ("x", "y", "rz")])

    def _initialize(self):
        # HolonomicBaseRobot._initialize asserts all 6 base joints are DOFs + sets their limits; on
        # this robot z/rx/ry are fixed, so skip that and configure only the 3 real base DOFs.
        super(HolonomicBaseRobot, self)._initialize()
        for c in ("x", "y", "rz"):
            j = self.joints[f"base_footprint_{c}_joint"]
            j.max_velocity = 1.5 if c in ("x", "y") else math.pi   # m.MAX_LINEAR_VELOCITY / MAX_ANGULAR_VELOCITY
            j.max_effort = 1000.0                                  # m.MAX_EFFORT
        del self.control_limits
        self._controller_config["base"]["control_limits"]["velocity"] = self.control_limits["velocity"]
        self._controller_config["base"]["control_limits"]["effort"] = self.control_limits["effort"]
        self.reload_controllers(self._controller_config)

    def set_position_orientation(self, position=None, orientation=None, frame="world"):
        # Only x, y, yaw are settable; z/roll/pitch are fixed by the chassis structure. Mirrors
        # HolonomicBaseRobot.set_position_orientation but writes the 3 base DOFs, not 6.
        assert frame in ["world", "scene"], f"Invalid frame '{frame}'. Must be 'world' or 'scene'."
        if position is None or orientation is None:
            cur_p, cur_o = self.get_position_orientation(frame=frame)
        position = cur_p if position is None else position
        orientation = cur_o if orientation is None else orientation
        position = th.as_tensor(position, dtype=th.float32)
        orientation = th.as_tensor(orientation, dtype=th.float32)
        if frame == "scene":
            assert self.scene is not None, "cannot set a scene-relative pose without a scene"
            position, orientation = self.scene.convert_scene_relative_pose_to_world(position, orientation)
        if og.sim.is_playing() and self.initialized:
            root_p, root_o = self.root_link.get_position_orientation()
            inv_p, inv_o = T.invert_pose_transform(root_p, root_o)
            rel_p, rel_o = T.pose_transform(inv_p, inv_o, position, orientation)
            yaw = T.mat2euler_intrinsic(T.quat2mat(rel_o))[2]
            self.set_joint_positions(positions=th.stack([rel_p[0], rel_p[1], yaw]), indices=self.base_idx, drive=False)
        else:
            super(HolonomicBaseRobot, self).set_position_orientation(position, orientation)
            if self._world_base_fixed_joint_prim is not None:
                self._world_base_fixed_joint_prim.GetAttribute("physics:localPos0").Set(tuple(position))
                self._world_base_fixed_joint_prim.GetAttribute("physics:localRot0").Set(
                    lazy.pxr.Gf.Quatf(*orientation[[3, 0, 1, 2]].tolist())
                )

    def set_linear_velocity(self, velocity):
        # Planar base: only x, y are linear DOFs (the world-frame vz is dropped -- z is fixed). Mirrors
        # HolonomicBaseRobot.set_linear_velocity (base_idx[:3]) but writes the 2 planar DOFs.
        orn = self.root_link.get_position_orientation()[1]
        v = T.quat2mat(orn).T @ velocity
        self.set_joint_velocities(v[:2], indices=self.base_idx[:2], drive=False)

    def set_angular_velocity(self, velocity):
        # Planar base: only yaw (rz) is an angular DOF; the world-frame yaw rate (wz) is the rz joint
        # velocity. Replaces HolonomicBaseRobot.set_angular_velocity (which drives rx/ry/rz = base_idx[3:]).
        self.set_joint_velocities(velocity[2:3], indices=self.base_idx[2:3], drive=False)

    @classproperty
    def n_arms(cls):
        return 1

    @classproperty
    def arm_names(cls):
        return ["0"]

    @cached_property
    def arm_link_names(self):
        return _ArmAliasedDict(
            {
                "0": [
                    "shoulder_link",
                    "half_arm_1_link",
                    "half_arm_2_link",
                    "forearm_link",
                    "spherical_wrist_1_link",
                    "spherical_wrist_2_link",
                    "bracelet_link",
                ]
            }
        )

    @cached_property
    def arm_joint_names(self):
        return _ArmAliasedDict({"0": [f"joint_{i}" for i in range(1, 8)]})

    @cached_property
    def eef_link_names(self):
        # Created by the importer's eef_vis_links: tool point 0.12 m out of
        # end_effector_link, z out of the fingertips, y across the fingers.
        return _ArmAliasedDict({"0": "eef_link"})

    @cached_property
    def finger_link_names(self):
        return _ArmAliasedDict({"0": ["hande_left_finger", "hande_right_finger"]})

    @cached_property
    def finger_joint_names(self):
        # Hand-E prismatic finger joints. q=0 fully closed, q=0.025 fully open.
        return _ArmAliasedDict({"0": ["hande_left_finger_joint", "hande_right_finger_joint"]})

    @property
    def _assisted_grasp_start_points(self):
        # Hand-E parallel-jaw: rays cast from the left finger pad toward the right finger pad,
        # crossing the grip pocket. Needed even in "physical" grasping mode: nav collision
        # checking (motion_planning_utils.detect_robot_collision_in_sim with ignore_obj_in_hand)
        # uses _find_gripper_raycast_collisions to identify the held object, which KeyErrors on
        # arm "0" without these (aborts the whole generation attempt whenever the robot contacts
        # anything mid-drive while carrying).
        return _ArmAliasedDict({"0": [
            GraspingPoint(link_name="hande_left_finger", position=th.tensor([0.0, 0.0, 0.0])),
            GraspingPoint(link_name="hande_left_finger", position=th.tensor([0.0, 0.0, 0.02])),
        ]})

    @property
    def _assisted_grasp_end_points(self):
        return _ArmAliasedDict({"0": [
            GraspingPoint(link_name="hande_right_finger", position=th.tensor([0.0, 0.0, 0.0])),
            GraspingPoint(link_name="hande_right_finger", position=th.tensor([0.0, 0.0, 0.02])),
        ]})

    @property
    def arm_workspace_range(self):
        return _ArmAliasedDict({"0": th.deg2rad(th.tensor([-45, 45], dtype=th.float32))})

    # ------------------------------------------------------------------
    # Phantom-arm aliasing for MoMaGen's bimanual data-generation core.
    #
    # The parents' arm-keyed lookups are wrapped so "left"/"right" resolve to
    # the single physical arm "0". Parent cached_properties are re-derived via
    # `.func(self)` (NOT super()): the parent descriptor would cache its
    # unwrapped dict in the instance __dict__ under the same attribute name,
    # silently bypassing the wrapper on subsequent lookups.
    # ------------------------------------------------------------------

    @property
    def trunk_control_idx(self):
        # TidyBot has no articulated trunk (it does not inherit ArticulatedTrunkRobot). MoMaGen /
        # OG generation code concatenates trunk+arm control indices (e.g. _execute_motion_plan,
        # _manipulation_control_idx, _validate_poses during navigation). Expose an empty index
        # tensor so those `th.cat([trunk_control_idx, arm_control_idx])` / index-assign sites are
        # no-ops for the trunk portion. dtype matches arm_control_idx (long) for th.cat.
        return th.empty(0, dtype=th.long)

    def q_to_action(self, q):
        # PhysX's PxArticulationJointReducedCoordinate.setDriveTarget rejects revolute drive
        # targets outside [-2*pi, 2*pi]. The Kinova continuous joints (1,3,5,7) have ~unbounded
        # (±1000 rad) position limits, so a motion-plan joint target can exceed 2*pi and flood
        # PhysX errors that destabilize the articulation (physics view then returns None mid-run).
        # Clamp the arm joint targets into [-2*pi, 2*pi] before building the action (the bounded
        # joints 2,4,6 are well inside this range, so they are unaffected).
        q = q.clone()
        ai = self.arm_control_idx[self.default_arm]
        q[ai] = th.clamp(q[ai], -2.0 * math.pi + 0.05, 2.0 * math.pi - 0.05)
        # Reimplements HolonomicBaseRobot.q_to_action for the TRUE 3-DOF base: base_idx is [x, y, rz]
        # (rz is index 2, not 5), and there is no z DOF -- the base_footprint z is a fixed constant, so
        # take it from the current base_footprint pose (keeps the planar transform's local z = 0).
        action = []
        for name, controller in self.controllers.items():
            command = q[controller.dof_idx]
            if isinstance(controller, HolonomicBaseJointController):
                cur_rz = self.get_joint_positions()[self.base_idx][2]
                delta_q = wrap_angle(command[2] - cur_rz)
                body_pose = T.relative_pose_transform(
                    *self.get_position_orientation(), *self.root_link.get_position_orientation()
                )
                cur_z = body_pose[0][2]
                canonical_pos = th.tensor([float(command[0]), float(command[1]), float(cur_z)], dtype=th.float32)
                local_pos = T.relative_pose_transform(canonical_pos, th.tensor([0.0, 0.0, 0.0, 1.0]), *body_pose)[0]
                command = th.tensor([local_pos[0], local_pos[1], delta_q])
            elif isinstance(controller, MultiFingerGripperController):
                command = th.tensor([1.0])
            action.append(controller._reverse_preprocess_command(command))
        action = th.cat(action, dim=0)
        assert action.shape[0] == self.action_dim, f"Action should have dimension {self.action_dim}, got {action.shape[0]}"
        return action

    @cached_property
    def arm_control_idx(self):
        return _ArmAliasedDict(ManipulationRobot.arm_control_idx.func(self))

    @cached_property
    def gripper_control_idx(self):
        return _ArmAliasedDict(ManipulationRobot.gripper_control_idx.func(self))

    @cached_property
    def arm_links(self):
        return _ArmAliasedDict(ManipulationRobot.arm_links.func(self))

    @cached_property
    def eef_links(self):
        return _ArmAliasedDict(ManipulationRobot.eef_links.func(self))

    @cached_property
    def finger_links(self):
        return _ArmAliasedDict(ManipulationRobot.finger_links.func(self))

    @cached_property
    def finger_joints(self):
        return _ArmAliasedDict(ManipulationRobot.finger_joints.func(self))

    @property
    def arm_action_idx(self):
        return _ArmAliasedDict(super().arm_action_idx)

    @property
    def gripper_action_idx(self):
        return _ArmAliasedDict(super().gripper_action_idx)

    @property
    def controller_action_idx(self):
        return _ControllerAliasedDict(super().controller_action_idx)

    def is_grasping(self, arm="default", candidate_obj=None):
        return super().is_grasping(arm=_normalize_arm(arm), candidate_obj=candidate_obj)

    def get_eef_pose(self, arm="default"):
        return super().get_eef_pose(arm=_normalize_arm(arm))

    def get_relative_eef_pose(self, arm="default", mat=False):
        return super().get_relative_eef_pose(arm=_normalize_arm(arm), mat=mat)

    def _get_proprioception_dict(self):
        # MoMaGen's obs processors (robomimic EnvOmniGibson.process_prop*) read
        # R1-shaped keys: trunk_qpos and arm/gripper/eef_{left,right}_*. Expose
        # bimanual aliases of the single arm's entries and an empty trunk so
        # those processors work unchanged.
        dic = super()._get_proprioception_dict()
        for key in [k for k in dic if "_0_" in k]:
            dic[key.replace("_0_", "_left_")] = dic[key]
            dic[key.replace("_0_", "_right_")] = dic[key]
        dic.setdefault("trunk_qpos", th.zeros(0))
        return dic

    @property
    def usd_path(self):
        # Hand-E USD imported via OG's import_custom_robot pipeline.
        return os.path.join(
            get_dataset_path("custom_dataset"),
            "objects/robot/tidybot/usd/tidybot.usda",
        )

    @property
    def curobo_path(self):
        # CuRobo configs live alongside the USD in custom_dataset (this robot was imported
        # via OG's import_custom_robot pipeline). The inherited ManipulationRobot.curobo_path
        # instead looks under omnigibson-robot-assets/models/tidybot/, which does not exist
        # for a custom-dataset robot -- so CuRobo motion planning (generate_dataset's arm MP,
        # ARM_NO_TORSO) needs this override to find tidybot_description_curobo_*.yaml.
        from omnigibson.action_primitives.curobo import CuRoboEmbodimentSelection

        base = os.path.join(get_dataset_path("custom_dataset"), "objects/robot/tidybot/curobo")
        return {
            emb_sel: os.path.join(base, f"tidybot_description_curobo_{emb_sel.value}.yaml")
            for emb_sel in CuRoboEmbodimentSelection
        }

    @property
    def disabled_collision_pairs(self):
        # Adjacent link pairs + Hand-E gripper bodies.
        return [
            ["base", "shoulder_link"],
            ["base", "half_arm_1_link"],
            ["arm_base_link", "shoulder_link"],
            ["arm_base_link", "half_arm_1_link"],
            ["bracelet_link", "hande_coupler"],
            ["bracelet_link", "spherical_wrist_2_link"],
            ["hande_coupler", "hande_link"],
            ["hande_link", "hande_left_finger"],
            ["hande_link", "hande_right_finger"],
        ]
