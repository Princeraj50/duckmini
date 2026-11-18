from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from duckmini.agent.multimodal_agent import MultimodalRobotAgent
from duckmini.config import CONFIG
from duckmini.simulation.duckmini_env import DuckMiniEnv
from duckmini.vision.overlay import (
    annotate_robot_vision,
    close_vision_window,
    show_vision_frame,
    wait_for_vision_window,
)
from duckmini.vision.robot_compositor import RobotFrameCompositor
from duckmini.vision.video_recorder import VideoRecorder


def load_policy(path: str | Path | None):
    if path is None:
        return None

    try:
        from stable_baselines3 import PPO
    except Exception:
        return None

    target = Path(path)
    if not target.exists():
        return None
    return PPO.load(str(target))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Duckmini robot control loop")
    parser.add_argument("--command", type=str, default=None, help="Manual command to run once")
    parser.add_argument("--voice", action="store_true", help="Use microphone capture instead of interactive text")
    parser.add_argument("--policy", type=str, default=None, help="Path to a trained biped PPO policy")
    parser.add_argument("--render", action="store_true", help="Render the MuJoCo view")
    parser.add_argument(
        "--show-vision",
        action="store_true",
        help="Composite the 3D robot over the camera frame with Gemini's decision",
    )
    parser.add_argument(
        "--record-video",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Save the --show-vision composite as MP4 (default: timestamped file under recordings/)",
    )
    parser.add_argument(
        "--demo-walk",
        action="store_true",
        help="Run an offline humanoid walking preview without camera or Gemini",
    )
    parser.add_argument(
        "--simulation-steps",
        type=int,
        default=None,
        help="Frames to simulate (default: 100 for --demo-walk, otherwise 1)",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=CONFIG.default_camera_index,
        help="OpenCV camera index to use (try 0, 1, or 2)",
    )
    args = parser.parse_args()
    if args.record_video is not None and (not args.command or not args.show_vision):
        parser.error("--record-video requires --command and --show-vision.")
    return args


def main() -> None:
    args = parse_args()
    render = args.render or args.demo_walk
    env = DuckMiniEnv(render_mode="human" if render else None)
    obs, _ = env.reset()
    if render:
        env.render()

    if args.demo_walk:
        try:
            steps = args.simulation_steps if args.simulation_steps is not None else 100
            print("Running offline humanoid gait preview (no camera or Gemini).")
            for _ in range(max(1, steps)):
                _, reward, terminated, truncated, info = env.step(
                    np.array([0.8, 0.0, 0.0], dtype=np.float32)
                )
                env.render()
                time.sleep(env.model.opt.timestep)
                if terminated or truncated:
                    break
            print(f"Demo complete: reward={reward}, info={info}")
            input("Simulation paused. Press Enter to close the viewer...")
        finally:
            env.close()
        return

    model = load_policy(args.policy)
    agent = MultimodalRobotAgent(camera_index=args.camera_index)
    show_vision = args.show_vision
    compositor: RobotFrameCompositor | None = None
    recorder: VideoRecorder | None = None

    try:
        if args.command:
            print("Capturing camera frame and preparing decision...", flush=True)
            decision, action, frame = agent.decide(args.command)
            if show_vision:
                if frame is None:
                    show_vision = False
                    if args.record_video is not None:
                        raise RuntimeError("Cannot record the composite because no camera frame was captured.")
                else:
                    compositor = RobotFrameCompositor(
                        env.model, width=frame.shape[1], height=frame.shape[0]
                    )
                    if args.record_video is not None:
                        if args.record_video:
                            recording_path = Path(args.record_video)
                        else:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            recording_path = Path("recordings") / f"duckmini_walk_{timestamp}.mp4"
                        recorder = VideoRecorder(
                            recording_path,
                            width=frame.shape[1],
                            height=frame.shape[0],
                            fps=1.0 / env.model.opt.timestep,
                        )
            steps = args.simulation_steps if args.simulation_steps is not None else 1
            for _ in range(max(1, steps)):
                step_action = action
                if model is not None and decision["command"] != "stop":
                    ppo_action, _ = model.predict(obs, deterministic=True)
                    step_action = np.clip(0.7 * action + 0.3 * ppo_action, -1.0, 1.0)
                obs, reward, terminated, truncated, info = env.step(step_action)
                if compositor is not None:
                    composite = compositor.compose(frame, env.data)
                    display_frame = annotate_robot_vision(composite, decision)
                    if recorder is not None:
                        recorder.write(display_frame)
                    show_vision = show_vision_frame(display_frame)
                    if not show_vision:
                        compositor.close()
                        compositor = None
                if args.render:
                    env.render()
                if args.render or compositor is not None:
                    time.sleep(env.model.opt.timestep)
                if terminated or truncated:
                    break
            if recorder is not None:
                recorder.close()
                recorder.verify()
                print(f"Recording saved: {recorder.path.resolve()}")
                recorder = None
            print(f"Decision: {decision}")
            print(f"Reward: {reward}, info={info}")
            if args.render:
                input("Simulation paused. Press Enter to close the viewer...")
            elif show_vision and frame is not None:
                wait_for_vision_window()
            return

        print("Duckmini control loop active. Enter commands or speak with --voice.")
        while True:
            raw_command = ""
            if args.voice:
                raw_command = agent.voice.listen()
            else:
                raw_command = input("Command (walk_forward|walk_backward|turn_left|turn_right|stop|quit): ").strip()

            if not raw_command:
                raw_command = "stop"

            if raw_command.lower() in {"quit", "exit", "q"}:
                break

            print("Capturing camera frame and preparing decision...", flush=True)
            decision, action, frame = agent.decide(raw_command)
            if show_vision and frame is not None and compositor is None:
                compositor = RobotFrameCompositor(
                    env.model, width=frame.shape[1], height=frame.shape[0]
                )
            if model is not None and decision["command"] != "stop":
                ppo_action, _ = model.predict(obs, deterministic=True)
                action = np.clip(0.7 * action + 0.3 * ppo_action, -1.0, 1.0)

            obs, reward, terminated, truncated, info = env.step(action)
            if compositor is not None and frame is not None:
                composite = compositor.compose(frame, env.data)
                display_frame = annotate_robot_vision(composite, decision)
                show_vision = show_vision_frame(display_frame)
                if not show_vision:
                    compositor.close()
                    compositor = None
            if args.render:
                env.render()
            print(f"Decision: {decision} | reward={reward:.3f} | info={info}")

            if terminated or truncated:
                obs, _ = env.reset()
    finally:
        agent.close()
        if recorder is not None:
            recorder.close()
        if compositor is not None:
            compositor.close()
        env.close()
        if args.show_vision:
            close_vision_window()


if __name__ == "__main__":
    main()
