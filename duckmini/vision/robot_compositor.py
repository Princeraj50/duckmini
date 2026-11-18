from __future__ import annotations

import cv2
import mujoco
import numpy as np


class RobotFrameCompositor:
    """Render the MuJoCo robot transparently and composite it over a camera photo."""

    def __init__(self, model: mujoco.MjModel, width: int, height: int):
        self.model = model
        self.floor_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = model.body("torso").id
        self.camera.distance = 2.3
        self.camera.azimuth = 135
        self.camera.elevation = -20

    def compose(self, frame: np.ndarray, data: mujoco.MjData) -> np.ndarray:
        height, width = frame.shape[:2]
        self.renderer.update_scene(data, camera=self.camera)
        self.renderer.enable_segmentation_rendering()
        segmentation = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(data, camera=self.camera)
        robot_rgb = self.renderer.render()

        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        robot_mask = (segmentation[:, :, 1] == geom_type) & (segmentation[:, :, 0] >= 0)
        if self.floor_geom_id >= 0:
            robot_mask &= segmentation[:, :, 0] != self.floor_geom_id

        rows, columns = np.where(robot_mask)
        if rows.size == 0:
            return frame.copy()

        pad = max(2, int(max(height, width) * 0.01))
        y0 = max(0, int(rows.min()) - pad)
        y1 = min(height, int(rows.max()) + pad + 1)
        x0 = max(0, int(columns.min()) - pad)
        x1 = min(width, int(columns.max()) + pad + 1)
        crop_rgb = robot_rgb[y0:y1, x0:x1]
        crop_mask = robot_mask[y0:y1, x0:x1].astype(np.uint8) * 255

        forward_distance = float(data.qpos[0])
        depth_progress = forward_distance / (abs(forward_distance) + 4.0)
        depth_progress = float(np.clip(depth_progress, -0.35, 0.8))
        size_scale = 1.0 - 0.55 * max(depth_progress, 0.0) + 0.25 * max(
            -depth_progress, 0.0
        )
        target_height = max(1, int(height * 0.5 * size_scale))
        target_width = max(1, int(width * 0.35))
        scale = min(target_height / crop_rgb.shape[0], target_width / crop_rgb.shape[1])
        render_width = max(1, int(crop_rgb.shape[1] * scale))
        render_height = max(1, int(crop_rgb.shape[0] * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        robot_bgr = cv2.cvtColor(
            cv2.resize(crop_rgb, (render_width, render_height), interpolation=interpolation),
            cv2.COLOR_RGB2BGR,
        )
        alpha_mask = cv2.resize(
            crop_mask, (render_width, render_height), interpolation=cv2.INTER_LINEAR
        )
        alpha_mask = cv2.GaussianBlur(alpha_mask, (3, 3), 0.6)
        alpha = (alpha_mask.astype(np.float32) / 255.0 * 0.98)[:, :, None]

        result = frame.copy()
        lateral_offset = float(np.clip(data.qpos[1] * 0.08, -0.42, 0.42))
        center_x = int(width * (0.5 - lateral_offset))
        x = int(np.clip(center_x - render_width // 2, 0, max(0, width - render_width)))
        bottom_fraction = float(np.clip(0.96 - 0.32 * depth_progress, 0.75, 0.98))
        bottom = int(height * bottom_fraction)
        y = int(np.clip(bottom - render_height, 0, max(0, height - render_height)))
        render_width = min(render_width, width - x)
        render_height = min(render_height, height - y)
        destination = result[y : y + render_height, x : x + render_width]
        source = robot_bgr[:render_height, :render_width]
        source_alpha = alpha[:render_height, :render_width]
        result[y : y + render_height, x : x + render_width] = (
            source * source_alpha + destination * (1.0 - source_alpha)
        ).astype(np.uint8)
        return result

    def close(self) -> None:
        self.renderer.close()
