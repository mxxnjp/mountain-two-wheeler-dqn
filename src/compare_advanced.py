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

# (Double, Dueling, PER)
VARIANTS = {
    "DQN": (False, False, False),
    "Double_DQN": (True, False, False),
    "Dueling_Double_DQN": (True, True, False),
}

class DuelingNet(nn.Module):
    def __init__(self, n_obs, n_actions):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(n_obs,32), nn.ReLU(), nn.Linear(32,32), nn.ReLU())
        self.value = nn.Linear(32,1)
        self.advantage = nn.Linear(32,n_actions)
    def forward(self, x):
        h = self.features(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)

def build_network(n_obs, n_actions, dueling=False):
    if dueling:
        return DuelingNet(n_obs, n_actions)
    return nn.Sequential(nn.Linear(n_obs,32), nn.ReLU(), nn.Linear(32,32), nn.ReLU(), nn.Linear(32,n_actions))

class PrioritizedReplay:
    def __init__(self, capacity, seed, alpha=0.6):
        self.capacity = capacity
        self.data = []
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.pos = 0
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
    def __len__(self): return len(self.data)
    def append(self, transition):
        priority = self.priorities[:len(self.data)].max() if self.data else 1.0
        if len(self.data) < self.capacity: self.data.append(transition)
        else: self.data[self.pos] = transition
        self.priorities[self.pos] = priority
        self.pos = (self.pos + 1) % self.capacity
    def sample(self, size, beta):
        p = self.priorities[:len(self.data)] ** self.alpha
        p /= p.sum()
        idx = self.rng.choice(len(self.data), size=size, replace=True, p=p)
        w = (len(self.data)*p[idx]) ** (-beta)
        w /= (len(self.data)*p.min()) ** (-beta)
        return [self.data[i] for i in idx], idx, w
    def update(self, idx, errors):
        for i, e in zip(idx, errors): self.priorities[i] = abs(float(e)) + 1e-6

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


def optimize_one(model, target_model, optimizer, transitions, *, gamma, double, weights=None):
    S = torch.as_tensor(np.asarray([v[0] for v in transitions]), dtype=torch.float32)
    A = torch.as_tensor([v[1] for v in transitions], dtype=torch.long)
    R = torch.as_tensor([v[2] for v in transitions], dtype=torch.float32)
    S1 = torch.as_tensor(np.asarray([v[3] for v in transitions]), dtype=torch.float32)
    T = torch.as_tensor([v[4] for v in transitions], dtype=torch.float32)
    with torch.no_grad():
        if double:
            next_action = model(S1).argmax(dim=1, keepdim=True)
            q_next = target_model(S1).gather(1,next_action).squeeze(1)
        else:
            q_next = target_model(S1).max(dim=1).values
        target = R + gamma*q_next*(1-T)
    pred = model(S).gather(1,A[:,None]).squeeze(1)
    td = target-pred
    # 기존 전체 Q 출력 MSE와 동일한 스케일 유지
    loss_each = td.square() / model(S[:1]).shape[1]
    if weights is not None:
        loss_each = loss_each * torch.as_tensor(weights,dtype=torch.float32)
    loss = loss_each.mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.item()), td.detach().abs().numpy()


def train_one(args, label: str, seed: int, output_dir: Path):
    double, dueling, per = VARIANTS[label]
    set_seed(seed)
    rng = random.Random(seed + 97)
    replay_rng = random.Random(seed + 197)
    env = make_env(args.rough)
    val_env = make_env(args.rough)
    n_obs, n_actions = env.observation_space.shape[0], env.action_space.n

    model = build_network(n_obs, n_actions, dueling)
    target_net = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    memory = PrioritizedReplay(args.memory, seed+197) if per else deque(maxlen=args.memory)
    epsilon = args.eps_start
    updates, total_steps = 0, 0
    best_val, best_state = -float("inf"), None
    train_rows, val_rows = [], []
    started = time.perf_counter()

    ep = 0
    while total_steps < args.train_steps:
        ep += 1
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
            if len(memory) >= args.learn_start:
                if per:
                    beta = min(1.0, 0.4 + 0.6 * total_steps / (args.train_steps))
                    batch, idx, weights = memory.sample(args.batch, beta)
                else:
                    batch = replay_rng.sample(memory, args.batch)
                    weights = None
                loss, errors = optimize_one(model, target_net, optimizer, batch,
                                            gamma=args.gamma, double=double, weights=weights)
                if per: memory.update(idx, errors)
                losses.append(loss)
                updates += 1
                if updates % args.copy_interval == 0:
                    target_net.load_state_dict(model.state_dict())

            ret += float(reward)
            steps += 1
            total_steps += 1
            epsilon = max(args.eps_min, epsilon * args.eps_decay)
            obs = nxt
            if total_steps % args.eval_every == 0 or total_steps == args.train_steps:
                metrics = evaluate(val_env, model, args.val_seeds)
                val_rows.append({"variant": label, "seed": seed, "episode": ep, "total_steps": total_steps, **metrics})
                if metrics["return"] > best_val:
                    best_val = metrics["return"]
                    best_state = copy.deepcopy(model.state_dict())
                print(f"{label} seed={seed} steps={total_steps}/{args.train_steps} val={metrics['return']:.2f}", flush=True)
            if terminated or truncated or total_steps >= args.train_steps:
                break

        train_rows.append({"variant": label, "seed": seed, "episode": ep,
                           "train_return": ret, "steps": steps,
                           "epsilon": epsilon, "total_steps": total_steps,
                           "complete_episode": bool(terminated or truncated),
                           "mean_loss": float(np.mean(losses)) if losses else float("nan")})

    completed = [r for r in train_rows if r["complete_episode"]]
    recent = completed[-100:]
    assert total_steps == args.train_steps
    model.load_state_dict(best_state)  # 선택 기준: 고정된 검증 시드 평균 보상
    safe_name = label.replace(" ", "_").replace("(", "").replace(")", "")
    model_path = output_dir / f"{safe_name}_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "variant": label, "seed": seed,
                "obs_dim": int(n_obs), "action_dim": int(n_actions), "dueling": dueling, "environment": "ProgressCar-v0"}, model_path)
    elapsed = time.perf_counter() - started
    env.close()
    val_env.close()
    return train_rows, val_rows, model, {
        "variant": label, "seed": seed, "best_val_return": best_val,
        "time_sec": elapsed, "total_steps": total_steps, "gradient_updates": updates,
        "checkpoint": str(model_path.name),
        "last100_return_mean": float(np.mean([r["train_return"] for r in recent])),
        "last100_return_std": float(np.std([r["train_return"] for r in recent])),
        "completed_episodes": len(completed),
        "last100_count": len(recent),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def plot_results(args, history: pd.DataFrame, validation: pd.DataFrame,
                 summary: pd.DataFrame, paths: dict, output_dir: Path):
    labels = list(VARIANTS.keys())
    colors = dict(zip(labels, plt.rcParams["axes.prop_cycle"].by_key()["color"][:4]))

    plt.figure(figsize=(11, 6))
    for label in labels:
        sub = history[history["variant"] == label]
        curves = []
        grid = np.arange(0, args.train_steps + 1, 1000)
        for _, group in sub.groupby("seed"):
            group = group[group["complete_episode"]].sort_values("total_steps")
            scores = group["train_return"].rolling(args.smooth_window, min_periods=1).mean()
            if len(group):
                curves.append(np.interp(grid, group["total_steps"], scores, left=np.nan, right=np.nan))
        if curves:
            arr = np.stack(curves)
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0, ddof=1)
            plt.plot(grid, mean, label=label, color=colors[label])
            plt.fill_between(grid, mean-std, mean+std, color=colors[label], alpha=.15)
    plt.title(f"Mountain-road Car: learning curves ({len(args.seeds)} seed(s))")
    plt.xlabel("Training environment steps")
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
        values = sub.pivot_table(index="total_steps", columns="seed", values="return")
        mean = values.mean(axis=1)
        std = values.std(axis=1)
        plt.plot(values.index, mean, marker="o", markersize=3, label=label, color=colors[label])
        plt.fill_between(values.index, mean-std, mean+std, color=colors[label], alpha=.15)
    plt.title("Greedy validation return (fixed validation seeds)")
    plt.xlabel("Training environment steps")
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
        ax.bar(range(len(labels)), means.values, yerr=stds.values if len(args.seeds) > 1 else None,
               capsize=3, color=[colors[name] for name in labels], alpha=0.85)
        ax.set_xticks(range(len(labels)), ["DQN", "DDQN", "D3QN"], rotation=0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Three DQN variants: held-out test seeds", fontsize=14)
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
    p = argparse.ArgumentParser(description="4차 동일 스텝 비교 (MuJoCo)")
    p.add_argument("--train-steps", type=int, default=50000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4], help="반복 실험 시드 (예: 0 1 2)")
    p.add_argument("--eval-every", type=int, default=5000)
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
    p.add_argument("--out", type=str, default="/content/drive/MyDrive/강화학습팀플/DQN_5차_동일스텝_5seed")
    args = p.parse_args(argv)
    if args.train_steps < 200 or args.batch < 1 or args.memory < args.batch:
        p.error("train-steps >= 200, batch >= 1, memory >= batch 이어야 합니다.")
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
    print(f"[실험] rough={args.rough}, steps={args.train_steps}, seeds={args.seeds}")
    print(f"[공통] 공통 특징층 8→32→32, gamma={args.gamma}, LR={args.lr}, "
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
            pd.DataFrame(histories).to_csv(out / "train_history.csv", index=False)
            pd.DataFrame(validations).to_csv(out / "validation_history.csv", index=False)
            pd.DataFrame(summary_rows).to_csv(out / "summary.csv", index=False)
            pd.DataFrame(test_rows).to_csv(out / "test_detail.csv", index=False)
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
