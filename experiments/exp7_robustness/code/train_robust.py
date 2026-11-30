"""7차 학습: 4차와 같은 학습 코드(compare_advanced.train_one)를 쓰되 학습 지형만 바꾼다.

--train-terrain v1      : 기존 지형 (4차와 같은 조건, seed 추가용)
--train-terrain random  : 에피소드마다 무작위 지형 (지형 무작위화, domain randomization)

이미 저장된 모델(.pt)은 건너뛰므로 Colab 연결이 끊겨도 같은 명령으로 이어서 실행할 수 있다.
--worker / --n-workers 로 작업을 나누어 여러 프로세스에서 동시에 학습할 수 있다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

import compare_advanced as ca
import terrain_env  # noqa: F401 — TerrainCar-v0 등록


def make_env_factory(train_terrain: str):
    def make_env(rough=True):
        import gymnasium as gym
        if train_terrain == "random":
            return gym.make("TerrainCar-v0", randomize=True)
        return gym.make("TerrainCar-v0", terrain=train_terrain)
    return make_env


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train-terrain", choices=["v1", "random"], required=True)
    p.add_argument("--variants", nargs="+", default=list(ca.VARIANTS))
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train-steps", type=int, default=50000)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=1)
    a = p.parse_args(argv)

    # 4차와 같은 하이퍼파라미터
    args = argparse.Namespace(
        train_steps=a.train_steps, eval_every=5000, batch=64, memory=2000, copy_interval=50,
        gamma=0.99, lr=0.001, eps_start=1.0, eps_decay=0.9995, eps_min=0.05, rough=True,
        learn_start=min(3 * 64, 2000), val_seeds=list(range(10000, 10003)))
    ca.make_env = make_env_factory(a.train_terrain)
    torch.set_num_threads(1)

    out = Path(a.out)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = [(v, s) for s in a.seeds for v in a.variants]
    mine = jobs[a.worker::a.n_workers]
    for variant, seed in mine:
        name = f"{variant}_seed{seed}"
        if (out / f"{name}.pt").exists():
            print(f"[skip] {name} 이미 있음", flush=True)
            continue
        print(f"[train] {a.train_terrain} {name}", flush=True)
        train_rows, val_rows, _, meta = ca.train_one(args, variant, seed, out)
        meta["train_terrain"] = a.train_terrain
        pd.DataFrame(train_rows).to_csv(logs / f"{name}_train.csv", index=False)
        pd.DataFrame(val_rows).to_csv(logs / f"{name}_val.csv", index=False)
        (logs / f"{name}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        print(f"[done] {name} {meta['time_sec']:.0f}s best_val={meta['best_val_return']:.1f}", flush=True)


if __name__ == "__main__":
    main()
