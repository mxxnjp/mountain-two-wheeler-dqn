"""6차: 1~5차 결과를 공통 지표로 묶어 종합 비교한다 (새 학습·시뮬레이션 없음).

공통 지표 (모든 실험의 test_detail.csv에서 같은 방식으로 다시 계산)
- goal_6m   : 200스텝을 버티고 6 m 이상 전진 (4차 이후 success 정의). 1차의 success는 "200스텝 생존"이라
              그대로 쓰지 않고 이 정의로 다시 계산한다.
- distance  : 최종 전진 거리 (m)
- lane_cm   : 평균 차선 이탈 |y| (cm)
- speed     : 평균 속도 (m/s) = distance / (steps * 0.1)
- return    : 2차 이후는 같은 progress_env 보상이라 비교 가능. 1차 보상은 척도가 달라 따로 표시한다.

실행: python experiments/exp6_overall_comparison/analyze.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

NAMES = {"DQN (both)": "DQN", "DQN_both": "DQN", "Double_DQN": "Double DQN", "Dueling_DQN": "Dueling DQN",
         "PER_DQN": "PER DQN", "Dueling_Double_DQN": "D3QN", "Q-network": "Q-network",
         "Target only": "Target only", "Replay only": "Replay only"}

SOURCES = [  # (stage, label, file, terrain filter)
    ("1", "1st: lecture env", "exp1_lecture_4variants/results/test_detail.csv", None),
    ("2", "2nd: progress reward", "exp2_progress_reward/results/test_detail.csv", None),
    ("3", "3rd: advanced variants", "exp3_advanced_4variants/results/test_detail.csv", None),
    ("4", "4th: 50k steps x 5 seeds", "exp4_same_steps_5seed/results/test_detail.csv", None),
    ("5", "5th: unseen terrain v2", "exp5_generalization_terrain2/results/test_detail_v2.csv", "v2"),
]


def load():
    frames = []
    for stage, label, rel, terrain in SOURCES:
        df = pd.read_csv(EXP / rel)
        if terrain:
            df = df[df["terrain"] == terrain]
        df = df.assign(stage=stage, stage_label=label, model=df["variant"].map(lambda v: NAMES.get(v, v)))
        df["distance"] = df["final_x"] if "distance" not in df else df["distance"]
        df["goal_6m"] = ((df["steps"] >= 200) & (df["distance"] >= 6.0)).astype(float)
        df["lane_cm"] = df["mean_abs_y"] * 100
        df["speed"] = df["distance"] / (df["steps"] * 0.1)
        df["comparable_return"] = df["return"] if stage != "1" else np.nan
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarize(d):
    per_model = (d.groupby(["stage", "stage_label", "model", "seed"])  # 학습 seed별 평균 먼저
                 .agg(goal_6m=("goal_6m", "mean"), distance=("distance", "mean"), lane_cm=("lane_cm", "mean"),
                      speed=("speed", "mean"), ret=("comparable_return", "mean"), slow=("slow_ratio", "mean"),
                      runs=("test_seed", "size"))
                 .reset_index())
    agg = (per_model.groupby(["stage", "stage_label", "model"])
           .agg(n_models=("seed", "size"), runs=("runs", "sum"),
                goal_6m=("goal_6m", "mean"), distance=("distance", "mean"), lane_cm=("lane_cm", "mean"),
                speed=("speed", "mean"), ret_mean=("ret", "mean"), ret_std=("ret", "std"), slow=("slow", "mean"),
                worst_model_goal=("goal_6m", "min"))
           .reset_index())
    return per_model, agg


def main():
    d = load()
    per_model, agg = summarize(d)
    per_model.to_csv(OUT / "per_model_common_metrics.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(OUT / "stage_variant_summary.csv", index=False, encoding="utf-8-sig")

    # 대표 계보: 각 단계에서 이후 단계로 이어진 모델
    lineage = [("1", "DQN"), ("2", "DQN"), ("3", "Double DQN"), ("3", "D3QN"),
               ("4", "DQN"), ("4", "Double DQN"), ("4", "D3QN"),
               ("5", "DQN"), ("5", "Double DQN"), ("5", "D3QN")]
    lin = pd.concat([agg[(agg.stage == s) & (agg.model == m)] for s, m in lineage])
    lin.to_csv(OUT / "lineage_summary.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(agg.to_string(index=False))
        print()
        print(lin.to_string(index=False))

    # 그림 1: 단계별 전 모델의 전진거리 / 차선이탈 / 6m 도달률
    order = agg.assign(key=agg.stage + " " + agg.model)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    colors = {"1": "#9aa5b1", "2": "#5b8def", "3": "#36b37e", "4": "#f5a623", "5": "#e5484d"}
    for ax, col, title in zip(axes, ["distance", "lane_cm", "goal_6m"],
                              ["Distance travelled (m)", "Mean lane deviation (cm)", "Reached 6 m in 200 steps"]):
        vals = order[col] * (100 if col == "goal_6m" else 1)
        ax.barh(order.key, vals, color=[colors[s] for s in order.stage])
        ax.invert_yaxis()
        ax.set_title(title)
        if col == "distance":
            ax.axvline(6.0, color="k", ls="--", lw=1)
        if col == "goal_6m":
            ax.set_xlim(0, 105)
    for s, lbl in dict(zip(agg.stage, agg.stage_label)).items():
        axes[0].bar(0, 0, color=colors[s], label=lbl)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9)
    fig.suptitle("Common metrics across all experiments (test seeds; stage 4/5 = mean of 5 training seeds)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "all_stages_common_metrics.png", dpi=150)

    # 그림 2: 2차 이후 보상(같은 보상함수) 분포, 학습 seed별 점
    sub = per_model[per_model.stage != "1"]
    groups = [(k, g["ret"].values) for k, g in sub.groupby(["stage", "model"], sort=True)]
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, ((s, m), v) in enumerate(groups):
        ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), v,
                   color=colors[s], s=40, zorder=3)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color="k", lw=2)
    ax.set_xticks(range(len(groups)), [f"{s}\n{m}" for (s, m), _ in groups], fontsize=8)
    ax.set_ylabel("Test return (progress reward)")
    ax.set_title("Return per trained model, stages 2-5 (same reward function; stage 5 = unseen terrain)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "return_by_stage.png", dpi=150)

    # 그림 3: 전진거리 vs 차선이탈 (테스트 주행 단위)
    fig, ax = plt.subplots(figsize=(8, 6))
    for s, g in d.groupby("stage"):
        ax.scatter(g.distance, g.lane_cm, s=10, alpha=0.5, color=colors[s], label=g.stage_label.iloc[0])
    ax.axvline(6.0, color="k", ls="--", lw=1)
    ax.set_xlabel("Distance travelled (m)")
    ax.set_ylabel("Mean lane deviation (cm)")
    ax.set_title("Every test run: progress vs lane keeping")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "distance_vs_lane.png", dpi=150)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
