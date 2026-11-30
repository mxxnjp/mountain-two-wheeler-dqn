"""7차 평가: 모든 모델·기준선을 같은 테스트 묶음에서 재학습 없이 평가한다.

테스트 묶음 (suite)
- v1     : 기존 지형, 테스트 seed 20000~20029
- v2     : 모형2, 테스트 seed 20000~20029
- random : 학습 분포와 같은 무작위 지형 30개 (학습에 쓰지 않은 지형), 지형마다 seed 1개
- steep  : 언덕 높이 +20% 무작위 지형 20개 (어떤 모델도 학습하지 않은 난이도)

모델 폴더는 "regime=경로" 형식으로 여러 개 준다. 예) v1=/x/models_v1 random=/x/models_random
history 폴더에는 1~3차 모델을 둔다(1차 모델은 상태 3차원이라 앞 3개 관측만 넘긴다).
결과 CSV에 이미 있는 (regime, variant, seed)는 건너뛰므로 이어서 실행할 수 있다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import gymnasium as gym

import terrain_env  # noqa: F401
from compare_advanced import build_network, rollout

SUITES = {
    "v1": [("v1", 20000 + i) for i in range(30)],
    "v2": [("v2", 20000 + i) for i in range(30)],
    "random": [(f"random:{k}", 21000 + k) for k in range(30)],
    "steep": [(f"steep:{k}", 22000 + k) for k in range(20)],
}


class FirstObs(torch.nn.Module):
    """1차 모델(상태 [y, ψ, ψ̇])용: 8차원 관측의 앞 3개만 사용."""
    def __init__(self, net, k):
        super().__init__()
        self.net, self.k = net, k

    def forward(self, x):
        return self.net(x[..., :self.k])


class RandomPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, x):
        return torch.as_tensor(self.rng.random((x.shape[0], 3)))


class ConstPolicy:
    def __init__(self, action):
        self.action = action

    def __call__(self, x):
        q = torch.zeros((x.shape[0], 3))
        q[:, self.action] = 1.0
        return q


def load_model(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # 팀이 저장한 체크포인트
    obs_dim = int(ckpt["obs_dim"])
    net = build_network(obs_dim, int(ckpt["action_dim"]), bool(ckpt.get("dueling", False)))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    if obs_dim != 8:
        net = FirstObs(net, obs_dim)
    return net, str(ckpt["variant"]), int(ckpt["seed"])


def run_suites(env, policy_factory, suites):
    rows = []
    for suite in suites:
        for spec, test_seed in SUITES[suite]:
            env.unwrapped.terrain_spec = spec
            metrics, _ = rollout(env, policy_factory(test_seed), test_seed)
            rows.append({"suite": suite, "terrain": spec, "test_seed": test_seed, **metrics})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[], help="regime=폴더 (여러 개)")
    p.add_argument("--baselines", action="store_true", help="항상 직진·무작위 정책도 평가")
    p.add_argument("--suites", nargs="+", default=list(SUITES))
    p.add_argument("--out", required=True, help="결과 CSV 경로")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=1)
    a = p.parse_args(argv)

    torch.set_num_threads(1)
    base = Path(a.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    # 작업자마다 별도 파일에 쓴다 (동시 쓰기 충돌 방지). 분석 시 test_detail*.csv를 모두 합친다.
    out = base.with_name(f"{base.stem}_w{a.worker}{base.suffix}") if a.n_workers > 1 else base
    done = set()
    for f in base.parent.glob(f"{base.stem}*{base.suffix}"):
        old = pd.read_csv(f)
        done |= set(zip(old.regime, old.variant, old.seed.astype(int)))

    jobs = []
    if a.baselines:
        jobs += [("baseline", "Always_straight", 0, lambda s: ConstPolicy(1)),
                 ("baseline", "Random_policy", 0, lambda s: RandomPolicy(s))]
    for item in a.models:
        regime, folder = item.split("=", 1)
        for path in sorted(Path(folder).glob("*.pt")):
            jobs.append((regime, path, None, None))
    jobs = jobs[a.worker::a.n_workers]

    env = gym.make("TerrainCar-v0", terrain="v1")
    for regime, what, seed, factory in jobs:
        if factory is None:
            net, variant, seed = load_model(what)
            factory = (lambda n: (lambda s: n))(net)
        else:
            variant = what
        if (regime, variant, seed) in done:
            continue
        rows = run_suites(env, factory, a.suites)
        df = pd.DataFrame([{"regime": regime, "variant": variant, "seed": seed, **r} for r in rows])
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        g = df.groupby("suite")["success"].mean().reindex(a.suites)
        print(f"[{regime}] {variant:<20s} seed={seed:<3d} 완주율 " +
              " ".join(f"{s}={v:.0%}" for s, v in g.items()), flush=True)
    env.close()


if __name__ == "__main__":
    main()
