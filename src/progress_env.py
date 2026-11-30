"""전진 보상 개선 환경. 원본 MyCar-v0는 변경하지 않는다."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
from car_env import MyCarEnv, ACTIONS
from rough_road import terrain_height

DT = 0.1
MIN_DX = 0.01  # 0.1초당 1cm (0.1m/s)
REF_DX = 0.04  # 기준 속도 0.4m/s
STALL_LIMIT = 20
GOAL_DISTANCE = 6.0


def progress_reward(dx, y, terminated=False):
    lane = float(np.clip(1 - abs(y) / 0.5, 0, 1))
    if dx < 0:
        reward = -0.2 - min(abs(dx) / REF_DX, 2.0)
    elif dx < MIN_DX:
        reward = -0.2
    else:
        reward = min(dx / REF_DX, 1.0) * lane
    return float(reward - 5.0 * bool(terminated))


class ProgressCarEnv(MyCarEnv):
    def __init__(self, render_mode=None, right_gear=0.16, rough=True):
        super().__init__(render_mode=render_mode, right_gear=right_gear, rough=rough)
        self.rough = rough
        self.stall_count = 0
        self.last_vx = 0.0
        self.start_x = 0.0
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)

    def _obs(self):
        base = super()._obs()
        x, y = self.data.qpos[:2]
        w, qx, qy, qz = self.data.qpos[3:7]
        pitch = np.arcsin(np.clip(2 * (w*qy - qz*qx), -1, 1))
        # 알려진 시뮬레이터 지형에서 전방 20cm 평균 경사 추정
        slope = float((terrain_height(x+0.2, y)-terrain_height(x,y))/0.2) if self.rough else 0.0
        return np.array([*base, self.last_vx, pitch, slope, x/20.0,
                         self.stall_count/STALL_LIMIT], dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.stall_count = 0
        self.last_vx = 0.0
        obs, info = super().reset(seed=seed, options=options)
        self.start_x = float(self.data.qpos[0])
        return obs, info

    def step(self, action):
        x_before = float(self.data.qpos[0])
        _, _, off_track, _, _ = super().step(action)
        dx = float(self.data.qpos[0]) - x_before
        self.last_vx = dx / (self.frame_skip * self.model.opt.timestep)
        self.stall_count = self.stall_count + 1 if dx < MIN_DX else 0
        stalled = self.stall_count >= STALL_LIMIT
        terminated = bool(off_track or stalled)
        obs = self._obs()
        reward = progress_reward(dx, float(obs[0]), terminated)
        return obs, reward, terminated, False, {
            'dx': dx, 'vx': self.last_vx, 'slow': dx < MIN_DX,
            'reverse': dx < 0, 'stalled': stalled, 'off_track': bool(off_track),
            'distance': float(self.data.qpos[0]) - self.start_x,
            'termination_reason': 'off_track' if off_track else ('stall' if stalled else 'none')
        }


gym.register(id='ProgressCar-v0', entry_point=ProgressCarEnv, max_episode_steps=200)
