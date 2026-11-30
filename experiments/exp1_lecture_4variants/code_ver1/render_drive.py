
import os
os.environ["MUJOCO_GL"] = "egl"

from pathlib import Path

import mujoco
import gymnasium as gym
import imageio.v2 as imageio

import car_env
from drive_test import controller

env = gym.make("MyCar-v0", rough=True)

obs, info = env.reset(seed=42)

model = env.unwrapped.model
data = env.unwrapped.data

camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.distance = 2.4
camera.azimuth = 130
camera.elevation = -30

output = Path(__file__).parent / "figures"
output.mkdir(exist_ok=True)

video_path = output / "mountain_drive_v2.mp4"

with mujoco.Renderer(
    model, height=480, width=800
) as renderer:

    with imageio.get_writer(
        str(video_path), fps=10
    ) as writer:

        for step in range(200):

            action = controller(obs)

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            camera.lookat[:] = [
                data.qpos[0] + 0.45,
                data.qpos[1],
                data.qpos[2]
            ]

            renderer.update_scene(
                data, camera=camera
            )

            writer.append_data(
                renderer.render().copy()
            )

            if terminated or truncated:
                break

env.close()

print("주행 영상 생성 완료:", video_path)
