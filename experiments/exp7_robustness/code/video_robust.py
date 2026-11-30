"""7차: 모델 하나를 지정 지형에서 주행시켜 mp4로 저장한다.

python video_robust.py --model X.pt --terrain v2 --seed 20000 --out v2_X.mp4
(Colab에서는 MUJOCO_GL=egl 환경변수가 필요하다.)
"""
import argparse

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

import terrain_env  # noqa: F401
from compare_advanced import greedy_action
from eval_robust import load_model


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--terrain", required=True)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    net, variant, seed = load_model(a.model)
    env = gym.make("TerrainCar-v0", terrain=a.terrain, render_mode="rgb_array")  # 차선도 이 지형 기준
    obs, _ = env.reset(seed=a.seed)
    frames = [env.unwrapped.render()]
    total, steps = 0.0, 0
    while True:
        obs, r, terminated, truncated, info = env.step(greedy_action(net, obs))
        frames.append(env.unwrapped.render())
        total, steps = total + r, steps + 1
        if terminated or truncated:
            break
    imageio.mimsave(a.out, [np.asarray(f) for f in frames], fps=10)
    print(f"{variant} seed={seed} {a.terrain}: {steps} steps, return {total:.1f}, "
          f"x={info['distance']:.2f} m, {info['termination_reason']} → {a.out}")
    env.close()


if __name__ == "__main__":
    main()
