"""9강 DQN 네 가지 구성 비교 — 업로드한 산악지형 이륜차 ProgressCar-v0 전용.

모델 (모두 8→32→32→3):
1. Q-network           : replay X, target X
2. Target only         : replay X, target O
3. Replay only         : replay O, target X
4. DQN (Replay+Target) : replay O, target O

사용 예 (원본 ZIP을 해제해 simlab/car 폴더를 만든 후):
    python compare_dqn_car.py --episodes 250 --seeds 0
    python compare_dqn_car.py --episodes 400 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import copy
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS = {
    "Q-network":     (False, False),
    "Target only":   (False, True),
    "Replay only":   (True, False),
    "DQN (both)":    (True, True),
}


def build_network(n_obs: int, n_actions: int) -> nn.Module:
    """강의 24p와 기존 train_car.py와 동일한 신경망 구조."""
    return nn.Sequential(
        nn.Linear(n_obs, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, n_actions),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(rough: bool):
    """전진 보상 개선 환경 사용."""
    import gymnasium as gym
    import progress_env  # noqa: F401 — ProgressCar-v0 등록
    return gym.make("ProgressCar-v0", right_gear=0.16, rough=rough)


def greedy_action(model, obs):
    x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        return int(model(x).argmax(dim=1).item())


def rollout(env, model, seed: int, *, record_path: bool = False, fixed_action=None):
    """학습하지 않는 테스트 1회. 종료 시 truncated와 terminated를 구분."""
    obs, _ = env.reset(seed=int(seed))
    total, abs_y, steps = 0.0, [], 0
    path = []
    slow, reverse = 0, 0
    start_x = float(env.unwrapped.data.qpos[0])
    while True:
        action = int(fixed_action) if fixed_action is not None else greedy_action(model, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        slow += int(info["slow"])
        reverse += int(info["reverse"])
        steps += 1
        total += float(reward)
        abs_y.append(abs(float(obs[0])))
        if record_path:
            # 원본 MyCarEnv 의 MuJoCo 차체 좌표: [x, y, z]
            xy = env.unwrapped.data.body("car").xpos[:2].copy()
            path.append(xy)
        if terminated or truncated:
            break
    # 시간 제한 200 스텝 완료 && 차선 이탈/방향 이탈로 종료되지 않음
    from progress_env import GOAL_DISTANCE
    distance = float(env.unwrapped.data.qpos[0]) - start_x
    success = (not bool(terminated)) and (steps >= 200) and (distance >= GOAL_DISTANCE)
    result = {
        "return": total,
        "steps": steps,
        "mean_abs_y": float(np.mean(abs_y)),
        "max_abs_y": float(np.max(abs_y)),
        "success": float(success),
        "final_x": float(env.unwrapped.data.qpos[0]),
        "distance": distance,
        "mean_speed": distance / (steps * 0.1),
        "slow_ratio": slow / steps,
        "reverse_ratio": reverse / steps,
        "stall_failure": float(info["stalled"]),
        "off_track_failure": float(info["off_track"]),
        "survival": float(not terminated and steps >= 200),
    }
    return result, np.asarray(path, dtype=np.float32).reshape(-1, 2)


def evaluate(env, model, seeds):
    records = [rollout(env, model, seed)[0] for seed in seeds]
    return {key: float(np.mean([r[key] for r in records])) for key in records[0]}


def optimize_one(model, target_model, optimizer, transitions, *, gamma: float, use_target: bool):
    """강의 25p: Y=q_w(S)를 복사해 선택 행동의 y[a]만 Bellman 목표로 교체."""
    S = torch.as_tensor(np.asarray([v[0] for v in transitions]), dtype=torch.float32)
    A = torch.as_tensor([v[1] for v in transitions], dtype=torch.long)
    R = torch.as_tensor([v[2] for v in transitions], dtype=torch.float32)
    S1 = torch.as_tensor(np.asarray([v[3] for v in transitions]), dtype=torch.float32)
    T = torch.as_tensor([v[4] for v in transitions], dtype=torch.float32)

    with torch.no_grad():
        Y = model(S).clone()
        future_net = target_model if use_target else model
        q_next = future_net(S1).max(dim=1).values
        td_target = R + gamma * q_next * (1.0 - T)
        Y[torch.arange(len(A)), A] = td_target

    loss = nn.functional.mse_loss(model(S), Y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_one(args, label: str, seed: int, output_dir: Path):
    use_replay, use_target = VARIANTS[label]
    set_seed(seed)
    rng = random.Random(seed + 97)
    replay_rng = random.Random(seed + 197)
    env = make_env(args.rough)
    val_env = make_env(args.rough)
    n_obs, n_actions = env.observation_space.shape[0], env.action_space.n

    model = build_network(n_obs, n_actions)
    target_net = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    memory = deque(maxlen=args.memory)
    epsilon = args.eps_start
    updates, total_steps = 0, 0
    best_val, best_state = -float("inf"), None
    train_rows, val_rows = [], []
    started = time.perf_counter()

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset(seed=seed * 1_000_000 + ep)
        ret, steps = 0.0, 0
        losses = []
        while True:
            if rng.random() < epsilon:
                action = rng.randrange(n_actions)
            else:
                action = greedy_action(model, obs)
            nxt, reward, terminated, truncated, _ = env.step(action)
            transition = (np.asarray(obs, dtype=np.float32).copy(), int(action),
                          float(reward), np.asarray(nxt, dtype=np.float32).copy(),
                          float(terminated))  # time-limit truncated는 terminal로 취급하지 않음
            memory.append(transition)
            if use_replay:
                # 메모리에 3*배치 이상 모인 뒤 무작위 미니배치 (9강 24p)
                if len(memory) >= args.learn_start:
                    batch = replay_rng.sample(memory, args.batch)
                else:
                    batch = None
            else:
                batch = [transition]
            if batch is not None:
                loss = optimize_one(model, target_net, optimizer, batch,
                                    gamma=args.gamma, use_target=use_target)
                losses.append(loss)
                updates += 1
                if use_target and updates % args.copy_interval == 0:
                    target_net.load_state_dict(model.state_dict())

            ret += float(reward)
            steps += 1
            total_steps += 1
            epsilon = max(args.eps_min, epsilon * args.eps_decay)
            obs = nxt
            if terminated or truncated:
                break

        train_rows.append({"variant": label, "seed": seed, "episode": ep,
                           "train_return": ret, "steps": steps,
                           "epsilon": epsilon,
                           "mean_loss": float(np.mean(losses)) if losses else float("nan")})

        if ep % args.eval_every == 0 or ep == args.episodes:
            metrics = evaluate(val_env, model, args.val_seeds)
            val_rows.append({"variant": label, "seed": seed, "episode": ep, **metrics})
            if metrics["return"] > best_val:
                best_val = metrics["return"]
                best_state = copy.deepcopy(model.state_dict())
            print(f"  {label:<13s} seed={seed}  {ep:4d}/{args.episodes} "
                  f"train={np.mean([r['train_return'] for r in train_rows[-min(20,len(train_rows)):]]):6.1f} "
                  f"val={metrics['return']:6.1f}  eps={epsilon:.3f}", flush=True)

    model.load_state_dict(best_state)  # 선택 기준: 고정된 검증 시드 평균 보상
    safe_name = label.replace(" ", "_").replace("(", "").replace(")", "")
    model_path = output_dir / f"{safe_name}_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "variant": label, "seed": seed,
                "obs_dim": n_obs, "action_dim": n_actions, "environment": "ProgressCar-v0"}, model_path)
    elapsed = time.perf_counter() - started
    env.close()
    val_env.close()
    return train_rows, val_rows, model, {
        "variant": label, "seed": seed, "best_val_return": best_val,
        "time_sec": elapsed, "total_steps": total_steps, "gradient_updates": updates,
        "checkpoint": str(model_path.name),
    }


def plot_results(args, history: pd.DataFrame, validation: pd.DataFrame,
                 summary: pd.DataFrame, paths: dict, output_dir: Path):
    labels = list(VARIANTS.keys())
    colors = dict(zip(labels, plt.rcParams["axes.prop_cycle"].by_key()["color"][:4]))

    plt.figure(figsize=(11, 6))
    for label in labels:
        sub = history[history["variant"] == label]
        curves = []
        for _, group in sub.groupby("seed"):
            scores = group.sort_values("episode")["train_return"].to_numpy()
            curves.append(scores)
        avg = np.mean(np.stack(curves), axis=0)
        smoothed = pd.Series(avg).rolling(args.smooth_window, min_periods=1).mean()
        plt.plot(np.arange(1, len(avg) + 1), smoothed, label=label, color=colors[label])
    plt.title(f"Mountain-road Car: learning curves ({len(args.seeds)} seed(s))")
    plt.xlabel("Training episode")
    plt.ylabel(f"Moving mean return ({args.smooth_window} episodes, max 200)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close()

    # 매 평가 시점별 평가 점수: 탐험 ε=0, 검증 시드는 고정
    plt.figure(figsize=(11, 5))
    for label in labels:
        sub = validation[validation["variant"] == label]
        values = sub.pivot_table(index="episode", columns="seed", values="return")
        plt.plot(values.index, values.mean(axis=1), marker="o", markersize=3,
                 label=label, color=colors[label])
    plt.title("Greedy validation return (fixed validation seeds)")
    plt.xlabel("Training episode")
    plt.ylabel("Validation mean return")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "validation_curves.png", dpi=160)
    plt.close()

    metrics = [("test_return", "Test return ↑"),
               ("test_success", "200 steps + 6m (%) ↑"),
               ("test_mean_abs_y", "Mean |lane error| (m) ↓"),
               ("test_distance", "Net forward distance (m) ↑"),
               ("test_mean_speed", "Mean forward speed (m/s) ↑"),
               ("test_slow_ratio", "Slow-step ratio (%) ↓"),
               ("test_stall_failure", "Stall failure (%) ↓"),
               ("time_sec", "Training + validation time (s) ↓")]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    for ax, (metric, title) in zip(axes.flat, metrics):
        means = summary.groupby("variant")[metric].mean().reindex(labels)
        stds = summary.groupby("variant")[metric].std().reindex(labels).fillna(0)
        if metric in ("test_success", "test_slow_ratio", "test_stall_failure"):
            means, stds = 100 * means, 100 * stds
        ax.bar(range(4), means.values, yerr=stds.values if len(args.seeds) > 1 else None,
               capsize=3, color=[colors[name] for name in labels], alpha=0.85)
        ax.set_xticks(range(4), ["Q-network", "+Target", "+Replay", "DQN"], rotation=0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Four DQN variants: held-out test seeds", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "test_comparison.png", dpi=160)
    plt.close(fig)

    plt.figure(figsize=(10, 5))
    plt.axhline(0.0, color="green", linestyle="--", linewidth=2, alpha=0.5,
                label="Target lane (y=0)")
    for label, coords in paths.items():
        if len(coords):
            plt.plot(coords[:, 0], coords[:, 1], label=label,
                     color=colors.get(label, "gray"), alpha=0.95)
    plt.xlabel("Position x (m)")
    plt.ylabel("Lane deviation y (m)")
    plt.title(f"Driving trajectories on mountain road (seed={args.path_seed})")
    plt.ylim(-0.65, 0.65)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "trajectories.png", dpi=160)
    plt.close()


def main(argv=None):
    p = argparse.ArgumentParser(description="9강 DQN 이륜차 4종 비교 (MuJoCo)")
    p.add_argument("--episodes", type=int, default=250, help="모델당 학습 에피소드 (보고서용 400 이상 권장)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="반복 실험 시드 (예: 0 1 2)")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--memory", type=int, default=2000)
    p.add_argument("--copy-interval", type=int, default=50)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-decay", type=float, default=0.9995)
    p.add_argument("--eps-min", type=float, default=0.05)
    p.add_argument("--smooth-window", type=int, default=20)
    p.add_argument("--flat", action="store_true", help="평지 실험으로 변경 (기본: 산악지형)")
    p.add_argument("--out", type=str, default="/content/drive/MyDrive/강화학습팀플/DQN_전진보상_비교실험")
    args = p.parse_args(argv)
    if args.episodes < 1 or args.batch < 1 or args.memory < args.batch:
        p.error("episodes >= 1, batch >= 1, memory >= batch 이어야 합니다.")
    if args.eval_every < 1 or args.copy_interval < 1:
        p.error("eval-every, copy-interval은 1 이상이어야 합니다.")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("시드가 중복되었습니다.")
    args.rough = not args.flat
    args.learn_start = min(3 * args.batch, args.memory)
    args.val_seeds = list(range(10000, 10003))
    args.test_seeds = list(range(20000, 20010))
    args.path_seed = 30000
    torch.set_num_threads(min(2, torch.get_num_threads()))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[실험] rough={args.rough}, episodes={args.episodes}, seeds={args.seeds}")
    print(f"[공통] 네트워크 8→32→32→3, gamma={args.gamma}, LR={args.lr}, "
          f"batch={args.batch}, replay={args.memory}, target copy={args.copy_interval}")

    histories, validations, summary_rows, test_rows, paths = [], [], [], [], {}
    # 산악지형 모델 생성 비용을 줄이기 위해 테스트 환경은 재사용
    test_env = make_env(args.rough)
    for label in VARIANTS:
        for seed in args.seeds:
            train_rows, val_rows, model, meta = train_one(args, label, seed, out)
            histories.extend(train_rows)
            validations.extend(val_rows)
            tests = []
            for test_seed in args.test_seeds:
                metrics, _ = rollout(test_env, model, test_seed)
                tests.append(metrics)
                test_rows.append({"variant": label, "seed": seed, "test_seed": test_seed, **metrics})
            meta.update({f"test_{metric}": float(np.mean([row[metric] for row in tests]))
                         for metric in tests[0]})
            summary_rows.append(meta)
            # 동일 시드 비교: 각 종류의 첫 번째 반복 모델로 시각화
            if seed == args.seeds[0]:
                _, path = rollout(test_env, model, args.path_seed, record_path=True)
                paths[label] = path

    test_env.close()
    history = pd.DataFrame(histories)
    validation = pd.DataFrame(validations)
    summary = pd.DataFrame(summary_rows)
    details = pd.DataFrame(test_rows)
    history.to_csv(out / "train_history.csv", index=False)
    validation.to_csv(out / "validation_history.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    details.to_csv(out / "test_detail.csv", index=False)
    plot_results(args, history, validation, summary, paths, out)

    print("\n=== 별도 테스트 시드 10개로 평가한 결과 (각 seed 반복 평균) ===")
    cols = ["test_return", "test_steps", "test_success", "test_mean_abs_y", "test_distance", "test_mean_speed", "test_slow_ratio", "test_stall_failure", "time_sec"]
    if len(args.seeds) == 1:
        print(summary.set_index("variant")[cols].round(3).to_string())
    else:
        table = summary.groupby("variant")[cols].agg(["mean", "std"])
        print(table.round(3).to_string())
    print(f"\n완료: {out}")
    for name in ["learning_curves.png", "validation_curves.png", "test_comparison.png",
                 "trajectories.png", "summary.csv", "test_detail.csv"]:
        print("  -", name)


if __name__ == "__main__":
    main()
