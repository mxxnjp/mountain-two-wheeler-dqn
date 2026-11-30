"""
9강 DQN 네 가지 구성 비교 - 산악지형 이륜차 MyCar-v0

모델 (모두 3 → 32 → 32 → 3)
1. Q-network   : Replay X, Target X
2. Target only : Replay X, Target O
3. Replay only : Replay O, Target X
4. DQN (both)  : Replay O, Target O

저장 경로:
내 드라이브/강화학습팀플/DQN_비교실험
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


# ============================================================
# 1. 결과 저장 경로
# ============================================================

SAVE_DIR = Path(
    "/content/drive/MyDrive/강화학습팀플/DQN_비교실험"
)


# ============================================================
# 2. 비교할 네트워크 4종
# ============================================================

VARIANTS = {
    "Q-network":   (False, False),
    "Target only": (False, True),
    "Replay only": (True, False),
    "DQN (both)":  (True, True),
}


# ============================================================
# 3. 신경망 구조
# ============================================================

def build_network(n_obs: int, n_actions: int) -> nn.Module:

    return nn.Sequential(
        nn.Linear(n_obs, 32),
        nn.ReLU(),

        nn.Linear(32, 32),
        nn.ReLU(),

        nn.Linear(32, n_actions),
    )


# ============================================================
# 4. 랜덤 시드 고정
# ============================================================

def set_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# 5. 기존 이륜차 시뮬레이션 환경
# ============================================================

def make_env(rough: bool):

    import gymnasium as gym
    import car_env

    return gym.make(
        "MyCar-v0",
        right_gear=0.16,
        rough=rough
    )


# ============================================================
# 6. Greedy 행동 선택
# ============================================================

def greedy_action(model, obs):

    x = torch.as_tensor(
        np.asarray(obs, dtype=np.float32)
    ).unsqueeze(0)

    with torch.no_grad():
        return int(model(x).argmax(dim=1).item())


# ============================================================
# 7. 모델 평가
# ============================================================

def rollout(
    env,
    model,
    seed: int,
    *,
    record_path: bool = False,
    fixed_action=None
):

    obs, _ = env.reset(seed=int(seed))

    total = 0.0
    abs_y = []
    steps = 0
    path = []

    while True:

        if fixed_action is not None:
            action = int(fixed_action)
        else:
            action = greedy_action(model, obs)

        obs, reward, terminated, truncated, _ = env.step(action)

        steps += 1
        total += float(reward)

        # 차선 이탈 거리 기록
        abs_y.append(abs(float(obs[0])))

        # 실제 차량의 주행 좌표 기록
        if record_path:

            xy = (
                env.unwrapped.data
                .body("car")
                .xpos[:2]
                .copy()
            )

            path.append(xy)

        if terminated or truncated:
            break

    # 200스텝 완주 여부
    success = (
        not bool(terminated)
        and steps >= 200
    )

    result = {
        "return": total,
        "steps": steps,
        "mean_abs_y": float(np.mean(abs_y)),
        "max_abs_y": float(np.max(abs_y)),
        "success": float(success),
        "final_x": float(env.unwrapped.data.qpos[0]),
    }

    return (
        result,
        np.asarray(path, dtype=np.float32).reshape(-1, 2)
    )


def evaluate(env, model, seeds):

    records = [
        rollout(env, model, seed)[0]
        for seed in seeds
    ]

    return {
        key: float(np.mean([r[key] for r in records]))
        for key in records[0]
    }


# ============================================================
# 8. Q-network 및 DQN 학습
# ============================================================

def optimize_one(
    model,
    target_model,
    optimizer,
    transitions,
    *,
    gamma: float,
    use_target: bool
):

    # 현재 상태
    S = torch.as_tensor(
        np.asarray([v[0] for v in transitions]),
        dtype=torch.float32
    )

    # 행동
    A = torch.as_tensor(
        [v[1] for v in transitions],
        dtype=torch.long
    )

    # 보상
    R = torch.as_tensor(
        [v[2] for v in transitions],
        dtype=torch.float32
    )

    # 다음 상태
    S1 = torch.as_tensor(
        np.asarray([v[3] for v in transitions]),
        dtype=torch.float32
    )

    # 종료 여부
    T = torch.as_tensor(
        [v[4] for v in transitions],
        dtype=torch.float32
    )

    with torch.no_grad():

        # 현재 Q값
        Y = model(S).clone()

        # Target Network 적용 여부
        if use_target:
            future_net = target_model
        else:
            future_net = model

        # 다음 상태에서 최대 Q값
        q_next = future_net(S1).max(dim=1).values

        # Bellman Target
        td_target = R + gamma * q_next * (1.0 - T)

        # 선택한 행동의 Q값만 교체
        Y[torch.arange(len(A)), A] = td_target

    # MSE Loss
    loss = nn.functional.mse_loss(
        model(S),
        Y
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    return float(loss.item())


# ============================================================
# 9. 모델별 학습
# ============================================================

def train_one(
    args,
    label: str,
    seed: int,
    output_dir: Path
):

    use_replay, use_target = VARIANTS[label]

    set_seed(seed)

    rng = random.Random(seed + 97)

    env = make_env(args.rough)
    val_env = make_env(args.rough)

    n_obs = env.observation_space.shape[0]
    n_actions = env.action_space.n

    # Online Network
    model = build_network(n_obs, n_actions)

    # Target Network
    target_net = copy.deepcopy(model)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # Replay Memory
    memory = deque(maxlen=args.memory)

    epsilon = args.eps_start

    updates = 0
    total_steps = 0

    best_val = -float("inf")
    best_state = None

    train_rows = []
    val_rows = []

    started = time.perf_counter()

    for ep in range(1, args.episodes + 1):

        obs, _ = env.reset(
            seed=seed * 1_000_000 + ep
        )

        ret = 0.0
        steps = 0
        losses = []

        while True:

            # Epsilon-greedy
            if rng.random() < epsilon:

                action = rng.randrange(n_actions)

            else:

                action = greedy_action(model, obs)

            # 환경에서 행동 수행
            nxt, reward, terminated, truncated, _ = (
                env.step(action)
            )

            # 경험 저장
            transition = (
                np.asarray(
                    obs,
                    dtype=np.float32
                ).copy(),

                int(action),

                float(reward),

                np.asarray(
                    nxt,
                    dtype=np.float32
                ).copy(),

                float(terminated)
            )

            memory.append(transition)

            # Experience Replay 적용 여부
            if use_replay:

                if len(memory) >= args.learn_start:

                    batch = rng.sample(
                        memory,
                        args.batch
                    )

                else:

                    batch = None

            else:

                # 가장 최근 경험 1개 사용
                batch = [transition]

            # 신경망 학습
            if batch is not None:

                loss = optimize_one(
                    model,
                    target_net,
                    optimizer,
                    batch,
                    gamma=args.gamma,
                    use_target=use_target
                )

                losses.append(loss)
                updates += 1

                # Target Network 주기적 갱신
                if (
                    use_target
                    and updates % args.copy_interval == 0
                ):

                    target_net.load_state_dict(
                        model.state_dict()
                    )

            ret += float(reward)
            steps += 1
            total_steps += 1

            # Epsilon 감소
            epsilon = max(
                args.eps_min,
                epsilon * args.eps_decay
            )

            obs = nxt

            if terminated or truncated:
                break

        # 에피소드별 학습 기록
        train_rows.append({
            "variant": label,
            "seed": seed,
            "episode": ep,
            "train_return": ret,
            "steps": steps,
            "epsilon": epsilon,
            "mean_loss": (
                float(np.mean(losses))
                if losses
                else float("nan")
            )
        })

        # 일정 에피소드마다 검증
        if (
            ep % args.eval_every == 0
            or ep == args.episodes
        ):

            metrics = evaluate(
                val_env,
                model,
                args.val_seeds
            )

            val_rows.append({
                "variant": label,
                "seed": seed,
                "episode": ep,
                **metrics
            })

            # 가장 높은 검증 성능의 모델 저장
            if metrics["return"] > best_val:

                best_val = metrics["return"]

                best_state = copy.deepcopy(
                    model.state_dict()
                )

            recent_return = np.mean([
                r["train_return"]
                for r in train_rows[-20:]
            ])

            print(
                f"{label:<13s} | "
                f"seed={seed} | "
                f"{ep:4d}/{args.episodes} | "
                f"Train={recent_return:6.1f} | "
                f"Val={metrics['return']:6.1f} | "
                f"Epsilon={epsilon:.3f}",
                flush=True
            )

    # 가장 좋은 검증 모델 불러오기
    model.load_state_dict(best_state)

    safe_name = (
        label.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    # 구글 드라이브에 모델 저장
    model_path = (
        output_dir / f"{safe_name}_seed{seed}.pt"
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "variant": label,
            "seed": seed,
            "obs_dim": n_obs,
            "action_dim": n_actions,
        },
        model_path
    )

    elapsed = time.perf_counter() - started

    env.close()
    val_env.close()

    return train_rows, val_rows, model, {
        "variant": label,
        "seed": seed,
        "best_val_return": best_val,
        "time_sec": elapsed,
        "total_steps": total_steps,
        "gradient_updates": updates,
        "checkpoint": str(model_path.name),
    }


# ============================================================
# 10. 비교 그래프 생성
# ============================================================

def plot_results(
    args,
    history: pd.DataFrame,
    validation: pd.DataFrame,
    summary: pd.DataFrame,
    paths: dict,
    output_dir: Path
):

    labels = list(VARIANTS.keys())

    colors = dict(
        zip(
            labels,
            plt.rcParams[
                "axes.prop_cycle"
            ].by_key()["color"][:4]
        )
    )

    # --------------------------------------------------------
    # 그래프 1. 학습 보상 비교
    # --------------------------------------------------------

    plt.figure(figsize=(11, 6))

    for label in labels:

        sub = history[
            history["variant"] == label
        ]

        curves = []

        for _, group in sub.groupby("seed"):

            scores = (
                group.sort_values("episode")
                ["train_return"]
                .to_numpy()
            )

            curves.append(scores)

        avg = np.mean(
            np.stack(curves),
            axis=0
        )

        smoothed = (
            pd.Series(avg)
            .rolling(
                args.smooth_window,
                min_periods=1
            )
            .mean()
        )

        plt.plot(
            np.arange(1, len(avg) + 1),
            smoothed,
            label=label,
            color=colors[label]
        )

    plt.axhline(
        190,
        linestyle="--",
        linewidth=1,
        color="gray",
        label="Target return = 190"
    )

    plt.title(
        f"Mountain-road Car: Learning Curves "
        f"({len(args.seeds)} seed(s))"
    )

    plt.xlabel("Training Episode")

    plt.ylabel(
        f"Moving Mean Return "
        f"({args.smooth_window} episodes)"
    )

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "learning_curves.png",
        dpi=160
    )

    plt.close()


    # --------------------------------------------------------
    # 그래프 2. 검증 성능 비교
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

    for label in labels:

        sub = validation[
            validation["variant"] == label
        ]

        values = sub.pivot_table(
            index="episode",
            columns="seed",
            values="return"
        )

        plt.plot(
            values.index,
            values.mean(axis=1),
            marker="o",
            markersize=3,
            label=label,
            color=colors[label]
        )

    plt.title(
        "Greedy Validation Return"
    )

    plt.xlabel("Training Episode")
    plt.ylabel("Validation Mean Return")

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "validation_curves.png",
        dpi=160
    )

    plt.close()


    # --------------------------------------------------------
    # 그래프 3. 최종 테스트 성능 비교
    # --------------------------------------------------------

    metrics = [
        ("test_return", "Test Return"),
        ("test_success", "Finish 200 Steps (%)"),
        ("test_mean_abs_y", "Mean Lane Error (m)"),
        ("time_sec", "Training + Validation Time (s)")
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8)
    )

    for ax, (metric, title) in zip(
        axes.flat,
        metrics
    ):

        means = (
            summary.groupby("variant")[metric]
            .mean()
            .reindex(labels)
        )

        stds = (
            summary.groupby("variant")[metric]
            .std()
            .reindex(labels)
            .fillna(0)
        )

        if metric == "test_success":

            means = 100 * means
            stds = 100 * stds

        ax.bar(
            range(4),
            means.values,
            yerr=(
                stds.values
                if len(args.seeds) > 1
                else None
            ),
            capsize=3,
            color=[
                colors[name]
                for name in labels
            ],
            alpha=0.85
        )

        ax.set_xticks(
            range(4),
            [
                "Q-network",
                "+Target",
                "+Replay",
                "DQN"
            ]
        )

        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Four DQN Variants: Held-out Test Seeds",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "test_comparison.png",
        dpi=160
    )

    plt.close(fig)


    # --------------------------------------------------------
    # 그래프 4. 실제 차량 주행 경로 비교
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.axhline(
        0.0,
        color="green",
        linestyle="--",
        linewidth=2,
        alpha=0.5,
        label="Target Lane (y=0)"
    )

    for label, coords in paths.items():

        if len(coords):

            plt.plot(
                coords[:, 0],
                coords[:, 1],
                label=label,
                color=colors.get(label, "gray"),
                alpha=0.95
            )

    plt.xlabel("Position x (m)")
    plt.ylabel("Lane Deviation y (m)")

    plt.title(
        f"Driving Trajectories on Mountain Road "
        f"(seed={args.path_seed})"
    )

    plt.ylim(-0.65, 0.65)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "trajectories.png",
        dpi=160
    )

    plt.close()


# ============================================================
# 11. 전체 비교 실험 실행
# ============================================================

def main(argv=None):

    p = argparse.ArgumentParser(
        description="9강 DQN 이륜차 4종 비교"
    )

    # 공통 하이퍼파라미터
    p.add_argument(
        "--episodes",
        type=int,
        default=250
    )

    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0]
    )

    p.add_argument(
        "--eval-every",
        type=int,
        default=25
    )

    p.add_argument(
        "--batch",
        type=int,
        default=64
    )

    p.add_argument(
        "--memory",
        type=int,
        default=2000
    )

    p.add_argument(
        "--copy-interval",
        type=int,
        default=50
    )

    p.add_argument(
        "--gamma",
        type=float,
        default=0.99
    )

    p.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    p.add_argument(
        "--eps-start",
        type=float,
        default=1.0
    )

    p.add_argument(
        "--eps-decay",
        type=float,
        default=0.9995
    )

    p.add_argument(
        "--eps-min",
        type=float,
        default=0.05
    )

    p.add_argument(
        "--smooth-window",
        type=int,
        default=20
    )

    p.add_argument(
        "--flat",
        action="store_true"
    )

    # 구글 드라이브 저장 경로
    p.add_argument(
        "--out",
        type=str,
        default=str(SAVE_DIR)
    )

    args = p.parse_args(argv)

    # 설정값 검사
    if (
        args.episodes < 1
        or args.batch < 1
        or args.memory < args.batch
    ):

        p.error(
            "episodes >= 1, batch >= 1, "
            "memory >= batch 이어야 합니다."
        )

    if (
        args.eval_every < 1
        or args.copy_interval < 1
    ):

        p.error(
            "eval-every와 copy-interval은 "
            "1 이상이어야 합니다."
        )

    if len(set(args.seeds)) != len(args.seeds):

        p.error("시드가 중복되었습니다.")

    # 산악지형 환경
    args.rough = not args.flat

    # Replay 학습 시작 조건
    args.learn_start = min(
        3 * args.batch,
        args.memory
    )

    # 검증용 시드
    args.val_seeds = list(
        range(10000, 10003)
    )

    # 테스트용 시드
    args.test_seeds = list(
        range(20000, 20010)
    )

    # 주행 경로 비교용 시드
    args.path_seed = 30000

    torch.set_num_threads(
        min(2, torch.get_num_threads())
    )

    # 구글 드라이브 연결 확인
    if not Path("/content/drive/MyDrive").is_dir():

        raise RuntimeError(
            "구글 드라이브를 먼저 연결해주세요."
        )

    # 저장 폴더 생성
    out = Path(args.out).resolve()

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("산악지형 이륜차 DQN 네트워크 비교 실험")
    print("=" * 65)

    print("산악지형:", args.rough)
    print("에피소드:", args.episodes)
    print("시드:", args.seeds)
    print("네트워크 구조: 3 → 32 → 32 → 3")
    print("Gamma:", args.gamma)
    print("Learning Rate:", args.lr)
    print("Batch Size:", args.batch)
    print("Replay Memory:", args.memory)
    print("Target Copy Interval:", args.copy_interval)
    print("저장 경로:", out)
    print("=" * 65)

    histories = []
    validations = []
    summary_rows = []
    test_rows = []
    paths = {}

    # 테스트 환경 생성
    test_env = make_env(args.rough)

    # 4가지 네트워크 학습
    for label in VARIANTS:

        print("\n" + "=" * 65)
        print("학습 모델:", label)
        print("=" * 65)

        for seed in args.seeds:

            train_rows, val_rows, model, meta = (
                train_one(
                    args,
                    label,
                    seed,
                    out
                )
            )

            histories.extend(train_rows)
            validations.extend(val_rows)

            tests = []

            # 학습에 사용하지 않은 테스트 시드 평가
            for test_seed in args.test_seeds:

                metrics, _ = rollout(
                    test_env,
                    model,
                    test_seed
                )

                tests.append(metrics)

                test_rows.append({
                    "variant": label,
                    "seed": seed,
                    "test_seed": test_seed,
                    **metrics
                })

            meta.update({
                f"test_{metric}": float(
                    np.mean([
                        row[metric]
                        for row in tests
                    ])
                )
                for metric in tests[0]
            })

            summary_rows.append(meta)

            # 동일한 시드에서 주행 경로 비교
            if seed == args.seeds[0]:

                _, path = rollout(
                    test_env,
                    model,
                    args.path_seed,
                    record_path=True
                )

                paths[label] = path

    test_env.close()


    # ========================================================
    # 12. 구글 드라이브에 CSV 저장
    # ========================================================

    history = pd.DataFrame(histories)
    validation = pd.DataFrame(validations)
    summary = pd.DataFrame(summary_rows)
    details = pd.DataFrame(test_rows)

    history.to_csv(
        out / "train_history.csv",
        index=False
    )

    validation.to_csv(
        out / "validation_history.csv",
        index=False
    )

    summary.to_csv(
        out / "summary.csv",
        index=False
    )

    details.to_csv(
        out / "test_detail.csv",
        index=False
    )


    # ========================================================
    # 13. 그래프 생성 및 저장
    # ========================================================

    plot_results(
        args,
        history,
        validation,
        summary,
        paths,
        out
    )


    # ========================================================
    # 14. 최종 비교 결과 출력
    # ========================================================

    print("\n" + "=" * 65)
    print("최종 테스트 결과")
    print("=" * 65)

    cols = [
        "test_return",
        "test_steps",
        "test_success",
        "test_mean_abs_y",
        "test_final_x",
        "time_sec"
    ]

    if len(args.seeds) == 1:

        print(
            summary.set_index("variant")[cols]
            .round(3)
            .to_string()
        )

    else:

        table = (
            summary.groupby("variant")[cols]
            .agg(["mean", "std"])
        )

        print(
            table.round(3).to_string()
        )

    print("\n모든 실험 완료")
    print("구글 드라이브 저장 위치:", out)

    print("\n저장된 결과 파일:")

    for file in sorted(out.iterdir()):

        print(" -", file.name)


if __name__ == "__main__":
    main()
