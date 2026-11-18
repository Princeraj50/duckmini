import base64
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import Mock

import cv2
import mujoco
import numpy as np

from duckmini.simulation.duckmini_env import (
    DuckMiniEnv,
    MAX_BALL_GROUND_FRICTION,
    MIN_BALL_GROUND_FRICTION,
)
from duckmini.web_server import (
    DuckminiWebController,
    decode_camera_image,
    make_request_handler,
)


class DuckminiWebServerTests(unittest.TestCase):
    def test_decode_camera_image_rejects_invalid_data(self):
        with self.assertRaisesRegex(ValueError, "required"):
            decode_camera_image("")
        with self.assertRaisesRegex(ValueError, "invalid"):
            decode_camera_image("data:image/jpeg;base64,not-base64!")

    def test_room_command_moves_and_renders_without_gemini_or_camera(self):
        controller = DuckminiWebController()
        self.addCleanup(controller.close)
        controller.reasoner.reason = Mock(
            side_effect=AssertionError("Room movement must not call Gemini.")
        )

        decision, frames = controller.submit_room_command("walk_forward")
        rendered_bytes, active, remaining = controller.next_room_frame()
        rendered = cv2.imdecode(
            np.frombuffer(rendered_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        self.assertEqual(decision["command"], "walk_forward")
        self.assertIn("Gemini are not required", decision["reason"])
        self.assertEqual(frames, 50)
        self.assertGreater(float(controller.env.data.qpos[0]), 0.0)
        self.assertTrue(active)
        self.assertEqual(remaining, 49)
        self.assertIsNotNone(rendered)
        self.assertEqual(rendered.shape, (600, 900, 3))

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
        controller.next_room_frame()
        self.assertGreater(float(controller.env.data.qpos[6]), 0.0)
        self.assertGreater(
            max(
                float(controller.env.data.qpos[qpos])
                for _, qpos, _, _ in controller.env._leg_qpos
            ),
            0.1,
        )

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

    def test_same_origin_stop_renders_composite_across_http_threads(self):
        controller = DuckminiWebController()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_request_handler(controller),
        )
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()

        def cleanup_server():
            server.shutdown()
            server.server_close()
            server_thread.join()
            controller.close()

        self.addCleanup(cleanup_server)
        base_url = f"http://127.0.0.1:{server.server_port}"

        wrong_host = urllib.request.Request(
            f"{base_url}/api/status",
            headers={"Host": "not-local.example"},
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(wrong_host, timeout=10)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

        untrusted_frame = urllib.request.Request(f"{base_url}/api/frame")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(untrusted_frame, timeout=10)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

        camera_frame = np.full((240, 320, 3), (70, 90, 110), dtype=np.uint8)
        encoded_ok, encoded = cv2.imencode(".jpg", camera_frame)
        self.assertTrue(encoded_ok)
        image_data = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
        payload = json.dumps({"command": "stop", "image": image_data}).encode("utf-8")
        command = urllib.request.Request(
            f"{base_url}/api/command",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Origin": base_url,
            },
            method="POST",
        )
        with urllib.request.urlopen(command, timeout=30) as response:
            decision = json.load(response)
        self.assertEqual(decision["decision"]["command"], "stop")

        frame_request = urllib.request.Request(
            f"{base_url}/api/frame",
            headers={"Sec-Fetch-Site": "same-origin"},
        )
        with urllib.request.urlopen(frame_request, timeout=30) as response:
            self.assertEqual(response.headers.get_content_type(), "image/jpeg")
            rendered = cv2.imdecode(
                np.frombuffer(response.read(), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
        self.assertIsNotNone(rendered)
        self.assertEqual(rendered.shape, camera_frame.shape)


if __name__ == "__main__":
    unittest.main()
