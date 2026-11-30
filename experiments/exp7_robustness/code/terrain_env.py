"""7차: 지형을 에피소드마다 바꿀 수 있는 전진 보상 환경 → "TerrainCar-v0".

terrain 지정 방법 (문자열)
- "v1", "v2"          : 원본 지형 / 모형2
- "random:<k>"        : 평가용 무작위 지형 k번 (학습 분포와 같은 분포, 학습에 안 쓴 시드)
- "steep:<k>"         : 언덕 높이 +20% 무작위 지형 k번 (어떤 모델도 학습하지 않은 난이도)
randomize=True 이면 reset(seed)마다 학습용 무작위 지형을 seed로부터 새로 뽑는다.
"""
import numpy as np
import gymnasium as gym

import rough_road as rr
from progress_env import ProgressCarEnv

TRAIN_TERRAIN_SALT = 1_234_567
EVAL_RANDOM_BASE = 9_000_000
EVAL_STEEP_BASE = 8_000_000


def resolve(spec):
    if isinstance(spec, dict):
        return dict(spec)
    if spec in rr.PRESETS:
        return dict(rr.PRESETS[spec])
    kind, k = spec.split(":")
    if kind == "random":
        return rr.sample_params(np.random.default_rng(EVAL_RANDOM_BASE + int(k)))
    if kind == "steep":
        return rr.sample_params(np.random.default_rng(EVAL_STEEP_BASE + int(k)), hill=rr.STEEP_HILL_HEIGHT)
    raise ValueError(f"알 수 없는 지형: {spec}")


def train_params(seed):
    return rr.sample_params(np.random.default_rng([TRAIN_TERRAIN_SALT, int(seed)]))


class TerrainProgressEnv(ProgressCarEnv):
    def __init__(self, render_mode=None, right_gear=0.16, rough=True, terrain="v1", randomize=False):
        self.terrain_spec = terrain
        self.randomize = randomize
        self.params = resolve(terrain)
        rr.set_params(self.params)                 # 모델 컴파일(차선 그림) 기준 지형
        super().__init__(render_mode=render_mode, right_gear=right_gear, rough=True)
        self._apply(self.params)

    def _apply(self, params):
        self.params = params
        rr.set_params(params)
        data, z_max = rr.hfield_values(params)
        self.model.hfield_data[:] = data
        self.model.hfield_size[0, 2] = z_max

    def reset(self, seed=None, options=None):
        options = options or {}
        if "terrain" in options:
            params = resolve(options["terrain"])
        elif self.randomize:
            params = train_params(seed if seed is not None else np.random.randint(1 << 30))
        else:
            params = resolve(self.terrain_spec)
        self._apply(params)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        rr.set_params(self.params)                 # 같은 프로세스의 다른 환경이 바꿨을 수 있음
        return super().step(action)


gym.register(id="TerrainCar-v0", entry_point=TerrainProgressEnv, max_episode_steps=200)
