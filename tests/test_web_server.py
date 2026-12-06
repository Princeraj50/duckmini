import unittest

import cv2
import mujoco
import numpy as np

from duckmini.simulation.duckmini_env import (
    DuckMiniEnv,
    MAX_BALL_GROUND_FRICTION,
    MIN_BALL_GROUND_FRICTION,
)
from duckmini.web_server import DuckminiWebController


class DuckminiWebServerTests(unittest.TestCase):
    def test_status_does_not_initialize_mujoco_environment(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)

        status = controller.status()

        self.assertTrue(status["ready"])
        self.assertFalse(status["simulation_initialized"])
        self.assertIsNone(controller._env)

    def test_room_command_moves_and_renders_in_the_fixed_room(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)

        decision, frames = controller.submit_room_command("walk_forward")
        rendered_bytes, active, remaining = controller.next_room_frame()
        rendered = cv2.imdecode(
            np.frombuffer(rendered_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        self.assertEqual(decision["command"], "walk_forward")
        self.assertIn("virtual MuJoCo room", decision["reason"])
        self.assertEqual(frames, 50)
        self.assertGreater(float(controller.env.data.qpos[0]), 0.0)
        self.assertTrue(active)
        self.assertEqual(remaining, 43)
        self.assertIsNotNone(rendered)
        self.assertEqual(rendered.shape, (240, 320, 3))

        def count_visible_scene_pixels():
            renderer = controller.env._renderer
            renderer.enable_segmentation_rendering()
            try:
                renderer.update_scene(
                    controller.env.data,
                    camera=controller.env._render_camera,
                )
                segmentation = renderer.render()
            finally:
                renderer.disable_segmentation_rendering()
            robot_geoms = [
                mujoco.mj_name2id(
                    controller.env.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    name,
                )
                for name in ("torso_shell", "head_shell", "left_knee_hinge")
            ]
            robot_pixels = (
                segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            ) & np.isin(segmentation[:, :, 0], robot_geoms)
            ball_pixels = []
            for color in ("red", "blue", "yellow"):
                geom_id = mujoco.mj_name2id(
                    controller.env.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    f"target_ball_{color}",
                )
                ball_pixels.append(
                    int(
                        np.count_nonzero(
                            (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                            & (segmentation[:, :, 0] == geom_id)
                        )
                    )
                )
            return int(np.count_nonzero(robot_pixels)), ball_pixels

        visible_robot_pixels, visible_ball_pixels = controller.simulation_thread.submit(
            count_visible_scene_pixels
        ).result()
        self.assertGreater(visible_robot_pixels, 100)
        self.assertTrue(all(count > 100 for count in visible_ball_pixels))

        controller.submit_room_command("turn_left")
        while controller.remaining_steps > 0:
            controller.next_room_frame()
        self.assertGreater(float(controller.env.data.qpos[6]), 0.0)
        self.assertGreater(
            max(
                float(controller.env.data.qpos[qpos])
                for _, qpos, _, _ in controller.env._leg_qpos
            ),
            0.1,
        )

    def test_execute_room_command_returns_eight_rendered_keyframes(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)

        decision, rendered_bytes, remaining = controller.execute_room_command(
            "walk_forward"
        )

        self.assertEqual(decision["command"], "walk_forward")
        self.assertEqual(remaining, 43)
        self.assertGreater(float(controller.env.data.qpos[0]), 0.0)
        first_frame = cv2.imdecode(
            np.frombuffer(rendered_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(first_frame)
        self.assertEqual(first_frame.shape, (240, 320, 3))

        for expected_remaining in (36, 29, 22, 15, 8, 1, 0):
            rendered_bytes, _, remaining = controller.next_room_frame()
            rendered = cv2.imdecode(
                np.frombuffer(rendered_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            self.assertEqual(remaining, expected_remaining)
            self.assertIsNotNone(rendered)
            self.assertEqual(rendered.shape, (240, 320, 3))
        self.assertEqual(controller.remaining_steps, 0)

    def test_room_reset_restores_default_pose_and_stops_motion(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)

        initial_qpos = controller.env.data.qpos.copy()
        controller.set_room_friction(0.75)
        controller.submit_room_command("walk_forward")
        controller.next_room_frame()
        self.assertGreater(float(controller.env.data.qpos[0]), 0.0)
        self.assertGreater(controller.remaining_steps, 0)

        decision, frame_bytes = controller.reset_room()
        frame = cv2.imdecode(
            np.frombuffer(frame_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        np.testing.assert_allclose(controller.env.data.qpos, initial_qpos)
        np.testing.assert_allclose(controller.env.data.qvel, 0.0)
        self.assertEqual(controller.remaining_steps, 0)
        self.assertEqual(controller.env.ball_ground_friction, 0.75)
        self.assertEqual(decision["command"], "reset")
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (240, 320, 3))

    def test_colored_balls_are_named_free_joints_for_future_training(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)

        model = controller.env.model
        for color in ("red", "blue", "yellow"):
            body_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"{color}_ball",
            )
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"{color}_ball_root",
            )
            geom_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                f"target_ball_{color}",
            )
            self.assertGreater(body_id, 0)
            self.assertGreaterEqual(joint_id, 0)
            self.assertEqual(model.jnt_type[joint_id], mujoco.mjtJoint.mjJNT_FREE)
            self.assertGreaterEqual(geom_id, 0)
            qpos_address = int(model.jnt_qposadr[joint_id])
            self.assertAlmostEqual(
                float(controller.env.data.qpos[qpos_address + 2]),
                0.18,
            )

    def test_walking_leg_kicks_red_ball_without_moving_lane_distractors(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)
        controller.env.reset()

        model = controller.env.model
        red_joint = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "red_ball_root",
        )
        blue_joint = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "blue_ball_root",
        )
        red_qpos = int(model.jnt_qposadr[red_joint])
        blue_qpos = int(model.jnt_qposadr[blue_joint])
        initial_blue_position = controller.env.data.qpos[blue_qpos : blue_qpos + 3].copy()

        for _ in range(50):
            controller.env.step(np.array([1.0, 0.0, 0.0]))

        self.assertGreater(float(controller.env.data.qpos[red_qpos]), 1.4)
        self.assertGreater(float(controller.env.data.qvel[model.jnt_dofadr[red_joint]]), 0.5)
        np.testing.assert_allclose(
            controller.env.data.qpos[blue_qpos : blue_qpos + 3],
            initial_blue_position,
            atol=0.02,
        )

    def test_ball_keeps_coasting_and_settles_after_robot_stops(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)
        controller.env.reset()
        controller.submit_room_command("walk_forward")

        model = controller.env.model
        red_joint = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "red_ball_root",
        )
        red_qpos = int(model.jnt_qposadr[red_joint])
        for _ in range(50):
            controller.env.step(controller.action)
        controller.remaining_steps = 0

        robot_pose = controller.env.data.qpos[
            controller.env._kinematic_qpos_indices
        ].copy()
        ball_position = controller.env.data.qpos[red_qpos : red_qpos + 3].copy()
        _, active, remaining = controller.next_room_frame()
        self.assertTrue(active)
        self.assertEqual(remaining, 0)
        self.assertGreater(
            float(controller.env.data.qpos[red_qpos]),
            float(ball_position[0]),
        )
        np.testing.assert_array_equal(
            controller.env.data.qpos[controller.env._kinematic_qpos_indices],
            robot_pose,
        )
        self.assertTrue(controller.status()["active"])

        def advance_until_rest():
            for frame in range(1500):
                if not controller.env.balls_have_kinetic_energy():
                    return frame
                controller.env.advance_ball_physics()
            return None

        settle_frames = controller.simulation_thread.submit(advance_until_rest).result()
        self.assertIsNotNone(settle_frames)

    def test_ball_ground_friction_changes_coast_distance(self):
        def coast_distance(friction):
            env = DuckMiniEnv()
            try:
                env.reset()
                env.set_ball_ground_friction(friction)
                red_joint = mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    "red_ball_root",
                )
                red_qpos = int(env.model.jnt_qposadr[red_joint])
                for _ in range(50):
                    env.step(np.array([1.0, 0.0, 0.0]))
                env.advance_ball_physics()
                start_x = float(env.data.qpos[red_qpos])
                for _ in range(100):
                    env.advance_ball_physics()
                return float(env.data.qpos[red_qpos]) - start_x
            finally:
                env.close()

        low_friction_distance = coast_distance(0.2)
        high_friction_distance = coast_distance(0.8)
        self.assertGreater(low_friction_distance, high_friction_distance)

    def test_ball_ground_friction_rejects_out_of_range_bounds(self):
        env = DuckMiniEnv()
        try:
            env.reset()
            with self.assertRaises(ValueError):
                env.set_ball_ground_friction(MIN_BALL_GROUND_FRICTION - 0.01)
            with self.assertRaises(ValueError):
                env.set_ball_ground_friction(MAX_BALL_GROUND_FRICTION + 0.01)
            with self.assertRaises(ValueError):
                env.set_ball_ground_friction(float("nan"))
            # Bounds themselves are accepted.
            env.set_ball_ground_friction(MIN_BALL_GROUND_FRICTION)
            env.set_ball_ground_friction(MAX_BALL_GROUND_FRICTION)
        finally:
            env.close()

    def test_room_bounds_stop_forward_motion_at_wall(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)

        for _ in range(200):
            _, _, _, _, info = controller.env.step(np.array([1.0, 0.0, 0.0]))

        self.assertLessEqual(float(controller.env.data.qpos[0]), 3.43)
        self.assertTrue(info["blocked"])
        self.assertEqual(info["forward_speed"], 0.0)

if __name__ == "__main__":
    unittest.main()
