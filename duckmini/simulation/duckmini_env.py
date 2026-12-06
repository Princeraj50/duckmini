from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from duckmini.config import CONFIG

ROOM_LIMIT = 3.65
ROBOT_CLEARANCE = 0.22
DEFAULT_BALL_GROUND_FRICTION = 0.6
MIN_BALL_GROUND_FRICTION = 0.05
MAX_BALL_GROUND_FRICTION = 1.0
BALL_RESTITUTION_COEFFICIENT = 0.1
BALL_RADIUS = 0.18
BALL_KINETIC_ENERGY_THRESHOLD = 1e-5
ROOM_RENDER_WIDTH = 480
ROOM_RENDER_HEIGHT = 360
ROOM_OBSTACLES = (
    (-2.65, 2.55, 0.70, 0.45),
    (1.80, 2.70, 0.86, 0.46),
    (-2.75, -2.35, 0.40, 0.40),
)


class DuckMiniEnv(gym.Env):
    """MuJoCo biped with a bounded virtual room and kinematic gait preview."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: str | None = None, asset_path: str | None = None):
        self.render_mode = render_mode
        asset = Path(asset_path) if asset_path is not None else CONFIG.asset_path
        self.model = mujoco.MjModel.from_xml_path(str(asset))
        self.data = mujoco.MjData(self.model)
        self._leg_qpos = [
            (self._joint_qpos_address("left_hip"), self._joint_qpos_address("left_knee"), 0.0, 1.0),
            (self._joint_qpos_address("right_hip"), self._joint_qpos_address("right_knee"), np.pi, -1.0),
        ]
        self._arm_qpos = [
            (self._joint_qpos_address("left_shoulder"), self._joint_qpos_address("left_elbow"), np.pi, 1.0),
            (self._joint_qpos_address("right_shoulder"), self._joint_qpos_address("right_elbow"), 0.0, -1.0),
        ]
        ball_joint_ids = [
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"{color}_ball_root",
            )
            for color in ("red", "blue", "yellow")
        ]
        if any(joint_id < 0 for joint_id in ball_joint_ids):
            raise ValueError("The MuJoCo room must define red, blue, and yellow ball joints.")
        self._ball_dof_addresses = tuple(
            int(self.model.jnt_dofadr[joint_id]) for joint_id in ball_joint_ids
        )
        ball_qpos_indices = np.concatenate(
            [
                np.arange(
                    self.model.jnt_qposadr[joint_id],
                    self.model.jnt_qposadr[joint_id] + 7,
                )
                for joint_id in ball_joint_ids
            ]
        )
        ball_dof_indices = np.concatenate(
            [
                np.arange(
                    self.model.jnt_dofadr[joint_id],
                    self.model.jnt_dofadr[joint_id] + 6,
                )
                for joint_id in ball_joint_ids
            ]
        )
        self._kinematic_qpos_indices = np.setdiff1d(
            np.arange(self.model.nq),
            ball_qpos_indices,
        )
        self._kinematic_dof_indices = np.setdiff1d(
            np.arange(self.model.nv),
            ball_dof_indices,
        )
        self._ball_floor_pair_ids = tuple(
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_PAIR,
                f"{color}_ball_floor",
            )
            for color in ("red", "blue", "yellow")
        )
        if any(pair_id < 0 for pair_id in self._ball_floor_pair_ids):
            raise ValueError("Each room ball must define a floor contact pair.")
        self._ball_ground_friction = DEFAULT_BALL_GROUND_FRICTION
        self.set_ball_ground_friction(DEFAULT_BALL_GROUND_FRICTION)
        self._gait_phase = 0.0

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            shape=(3,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(12,),
            dtype=np.float32,
        )

        self._state = np.zeros(12, dtype=np.float32)
        self._renderer = None
        self._viewer = None
        self._last_reward = 0.0

    def _joint_qpos_address(self, joint_name: str) -> int:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Missing joint in MuJoCo model: {joint_name}.")
        return int(self.model.jnt_qposadr[joint_id])

    @property
    def ball_ground_friction(self) -> float:
        return self._ball_ground_friction

    def set_ball_ground_friction(self, coefficient: float) -> float:
        if (
            not np.isfinite(coefficient)
            or coefficient < MIN_BALL_GROUND_FRICTION
            or coefficient > MAX_BALL_GROUND_FRICTION
        ):
            raise ValueError(
                "Ball-ground friction must be between "
                f"{MIN_BALL_GROUND_FRICTION} and {MAX_BALL_GROUND_FRICTION}."
            )

        friction = float(coefficient)
        pair_friction = np.array(
            [
                friction,
                friction,
                friction * 0.1,
                friction * 0.01,
                friction * 0.01,
            ],
            dtype=np.float64,
        )
        for pair_id in self._ball_floor_pair_ids:
            self.model.pair_friction[pair_id] = pair_friction
        self._ball_ground_friction = friction
        return friction

    def balls_have_kinetic_energy(self) -> bool:
        for dof_address in self._ball_dof_addresses:
            body_id = int(self.model.dof_bodyid[dof_address])
            mass = float(self.model.body_mass[body_id])
            inertia = self.model.body_inertia[body_id]
            linear_velocity = self.data.qvel[dof_address : dof_address + 3]
            angular_velocity = self.data.qvel[dof_address + 3 : dof_address + 6]
            kinetic_energy = (
                0.5 * mass * float(np.dot(linear_velocity, linear_velocity))
                + 0.5 * float(np.dot(inertia, angular_velocity**2))
            )
            if kinetic_energy > BALL_KINETIC_ENERGY_THRESHOLD:
                return True
        return False

    def advance_ball_physics(self) -> None:
        self.data.qvel[self._kinematic_dof_indices] = 0.0
        self._state[7:10] = 0.0
        self._state[10:12] = 0.0
        self._advance_ball_physics()

    def _reset_state(self) -> None:
        self._gait_phase = 0.0
        self._state = np.array(
            [
                0.0,
                0.0,
                CONFIG.nominal_body_height,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )
        self.data.qpos[:7] = np.array(
            [0.0, 0.0, CONFIG.nominal_body_height, 1.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        self.data.qvel[:6] = 0.0
        self.data.qpos[7:] = self.model.qpos0[7:]
        self.data.qvel[6:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _observation(self) -> np.ndarray:
        obs = np.array(
            [
                self._state[0],
                self._state[1],
                self._state[2],
                self._state[3],
                self._state[4],
                self._state[5],
                self._state[6],
                self._state[7],
                self._state[8],
                self._state[9],
                self._state[10],
                self._state[11],
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._reset_state()
        obs = self._observation()
        return obs, {"status": "initialized"}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        forward = float(np.clip(action[0], -1.0, 1.0))
        turn = float(np.clip(action[1], -1.0, 1.0))
        stance = float(np.clip(action[2], -1.0, 1.0))

        self._state[2] = max(0.38, self._state[2] + (0.45 * stance) * 0.01)

        self._state[7] = forward
        self._state[8] = turn
        self._state[9] = stance
        self._state[11] = self._state[8] * 0.5

        yaw = float(self._state[5] + turn * 0.035)
        yaw = (yaw + np.pi) % (2.0 * np.pi) - np.pi
        proposed_x = float(self._state[0] + forward * 0.025 * np.cos(yaw))
        proposed_y = float(self._state[1] + forward * 0.025 * np.sin(yaw))
        blocked = self._room_position_blocked(proposed_x, proposed_y)
        if not blocked:
            self._state[0] = proposed_x
            self._state[1] = proposed_y
        else:
            self._state[7] = 0.0
        self._state[10] = self._state[7] * 0.5
        self._state[5] = yaw
        self._state[6] = float(np.cos(yaw * 0.5))

        self.data.qpos[:7] = np.array(
            [
                self._state[0],
                self._state[1],
                self._state[2],
                self._state[6],
                0.0,
                0.0,
                np.sin(yaw * 0.5),
            ],
            dtype=np.float32,
        )
        self.data.qvel[:6] = np.array(
            [
                self._state[7] * np.cos(yaw),
                self._state[7] * np.sin(yaw),
                0.0,
                0.0,
                0.0,
                turn * 0.035 / self.model.opt.timestep,
            ],
            dtype=np.float32,
        )
        motion = min(1.0, abs(self._state[7]) + abs(turn) * 0.65)
        if motion > 0.05:
            self._gait_phase = (
                self._gait_phase + 2.0 * np.pi * 1.8 * self.model.opt.timestep
            ) % (2.0 * np.pi)
        direction = -1.0 if self._state[7] < 0 else 1.0
        for hip_qpos, knee_qpos, phase_offset, side in self._leg_qpos:
            leg_phase = direction * self._gait_phase + phase_offset
            swing = float(np.sin(leg_phase))
            lift = max(0.0, swing)
            self.data.qpos[hip_qpos] = float(
                np.clip(0.36 * self._state[7] * swing + 0.16 * turn * side, -0.75, 0.75)
            )
            self.data.qpos[knee_qpos] = 0.82 * motion * lift
        for shoulder_qpos, elbow_qpos, phase_offset, side in self._arm_qpos:
            arm_swing = float(np.sin(direction * self._gait_phase + phase_offset))
            self.data.qpos[shoulder_qpos] = (
                -0.22 * self._state[7] * arm_swing + 0.08 * turn * side
            )
            self.data.qpos[elbow_qpos] = 0.16 * motion * max(0.0, arm_swing)
        self._advance_ball_physics()

        obs = self._observation()
        forward_reward = CONFIG.reward_weights["forward"] * self._state[7]
        turn_reward = CONFIG.reward_weights["turn"] * (1.0 - abs(turn))
        posture_reward = CONFIG.reward_weights["posture"] * max(
            0.0, 1.0 - abs(self._state[2] - CONFIG.nominal_body_height)
        )
        stability_reward = CONFIG.reward_weights["stability"] * max(0.0, 1.0 - abs(turn))
        energy_penalty = CONFIG.reward_weights["energy"] * (abs(forward) + abs(turn) + abs(stance))
        fall_penalty = 0.0
        if self._state[2] < 0.5:
            fall_penalty = CONFIG.reward_weights["fall_penalty"]

        reward = forward_reward + turn_reward + posture_reward + stability_reward + energy_penalty + fall_penalty
        self._last_reward = float(reward)

        terminated = bool(self._state[2] <= 0.38)
        truncated = False
        info = {
            "forward_speed": float(self._state[7]),
            "turn_rate": float(turn),
            "body_height": float(self._state[2]),
            "reward": self._last_reward,
            "blocked": blocked,
        }

        return obs, reward, terminated, truncated, info

    def _advance_ball_physics(self) -> None:
        # Integrate MuJoCo contacts for the balls without advancing the commanded gait.
        kinematic_qpos = self.data.qpos[self._kinematic_qpos_indices].copy()
        kinematic_qvel = self.data.qvel[self._kinematic_dof_indices].copy()
        mujoco.mj_step(self.model, self.data)
        self.data.qpos[self._kinematic_qpos_indices] = kinematic_qpos
        self.data.qvel[self._kinematic_dof_indices] = kinematic_qvel
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _room_position_blocked(x: float, y: float) -> bool:
        if abs(x) > ROOM_LIMIT - ROBOT_CLEARANCE or abs(y) > ROOM_LIMIT - ROBOT_CLEARANCE:
            return True
        return any(
            abs(x - obstacle_x) < half_width + ROBOT_CLEARANCE
            and abs(y - obstacle_y) < half_depth + ROBOT_CLEARANCE
            for obstacle_x, obstacle_y, half_width, half_depth in ROOM_OBSTACLES
        )

    def render(self):
        if self.render_mode is None:
            return None
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer

                self._viewer = viewer.launch_passive(self.model, self.data)
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._viewer.cam.trackbodyid = self.model.body("torso").id
                self._viewer.cam.distance = 2.3
                self._viewer.cam.azimuth = 135
                self._viewer.cam.elevation = -20
            self._viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(
                    self.model,
                    height=ROOM_RENDER_HEIGHT,
                    width=ROOM_RENDER_WIDTH,
                )
                self._render_camera = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(self._render_camera)
                self._render_camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self._render_camera.trackbodyid = self.model.body("torso").id
                self._render_camera.distance = 5.4
                self._render_camera.azimuth = 135
                self._render_camera.elevation = -40
            self._renderer.update_scene(self.data, camera=self._render_camera)
            return self._renderer.render()

        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
