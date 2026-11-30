"""5차: 학습된 모델을 재학습 없이 지정 지형에서 평가한다.

현재 작업 폴더(cwd)의 rough_road.py가 평가 지형을 결정한다.
노트북에서 지형별 폴더(terrain_v1/car, terrain_v2/car)를 cwd로 하여 각각 실행한다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_advanced import build_network, make_env, rollout


def load_model(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["obs_dim"] == 8, f"{path.name}: 전진 보상 환경(obs 8차원) 모델이 아닙니다."
    net = build_network(ckpt["obs_dim"], ckpt["action_dim"], ckpt.get("dueling", False))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt["variant"], int(ckpt["seed"])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help=".pt 파일이 있는 폴더")
    p.add_argument("--terrain", required=True, help="결과에 기록할 지형 이름")
    p.add_argument("--test-seeds", type=int, nargs=2, default=[20000, 30], metavar=("START", "COUNT"))
    p.add_argument("--path-seed", type=int, default=30000)
    p.add_argument("--out", required=True, help="결과 저장 폴더")
    args = p.parse_args(argv)

    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.test_seeds[0], args.test_seeds[0] + args.test_seeds[1]))
    env = make_env(rough=True)
    rows, paths = [], {}
    for ckpt_path in sorted(Path(args.models).glob("*.pt")):
        net, variant, train_seed = load_model(ckpt_path)
        for s in seeds:
            metrics, _ = rollout(env, net, s)
            rows.append({"terrain": args.terrain, "variant": variant, "seed": train_seed,
                         "test_seed": s, **metrics})
        _, path = rollout(env, net, args.path_seed, record_path=True)
        paths[f"{variant}|{train_seed}"] = path
        mean_ret = np.mean([r["return"] for r in rows[-len(seeds):]])
        print(f"[{args.terrain}] {variant:<20s} seed={train_seed} return={mean_ret:7.2f}", flush=True)
    env.close()
    pd.DataFrame(rows).to_csv(out / f"test_detail_{args.terrain}.csv", index=False)
    np.savez(out / f"paths_{args.terrain}.npz", **paths)
    print("저장:", out / f"test_detail_{args.terrain}.csv")


if __name__ == "__main__":
    main()
