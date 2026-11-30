"""7차 분석: eval_robust.py 결과(test_detail*.csv)로 표·검정·그림을 만든다.

python analyze_exp8.py --eval-dir <test_detail*.csv 폴더> --out <결과 폴더>
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SUITES = ["v1", "v2", "random", "steep"]
SUITE_LABEL = {"v1": "v1 (train)", "v2": "v2 (model 2)", "random": "random terrains", "steep": "steep (+20% hills)"}
MAIN = ["DQN", "Double_DQN", "Dueling_Double_DQN"]
SHORT = {"DQN": "DQN", "Double_DQN": "DDQN", "Dueling_Double_DQN": "D3QN"}
FAIL_THRESHOLD = 0.5   # 모델의 완주율이 50% 미만이면 "실패한 모델"


def bootstrap_ci(x, n=5000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(a.eval_dir).glob("test_detail*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d.drop_duplicates(["regime", "variant", "seed", "suite", "terrain", "test_seed"])
    d["lane_cm"] = d["mean_abs_y"] * 100

    per_model = (d.groupby(["regime", "variant", "seed", "suite"])
                 .agg(goal=("success", "mean"), ret=("return", "mean"), stall=("stall_failure", "mean"),
                      off_track=("off_track_failure", "mean"), distance=("distance", "mean"),
                      lane_cm=("lane_cm", "mean"), runs=("test_seed", "size"))
                 .reset_index())
    per_model["failed_model"] = per_model["goal"] < FAIL_THRESHOLD
    per_model.to_csv(out / "per_model.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (regime, variant, suite), g in per_model.groupby(["regime", "variant", "suite"]):
        lo, hi = bootstrap_ci(g["goal"])
        rows.append({"regime": regime, "variant": variant, "suite": suite, "n_models": len(g),
                     "goal_mean": g["goal"].mean(), "goal_ci_low": lo, "goal_ci_high": hi,
                     "failed_models": int(g["failed_model"].sum()),
                     "return_mean": g["ret"].mean(), "return_std": g["ret"].std(),
                     "stall_rate": g["stall"].mean(), "lane_cm": g["lane_cm"].mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    lines = []

    # (1) v1로 학습한 세 알고리즘 비교 (학습 seed 전체)
    lines.append("## (1) 기존 지형(v1) 학습 모델: 알고리즘 비교")
    v1m = per_model[(per_model.regime == "v1") & per_model.variant.isin(MAIN)]
    for suite in SUITES:
        s = v1m[v1m.suite == suite]
        if s.empty:
            continue
        groups = [s[s.variant == v]["goal"].values for v in MAIN]
        desc = ", ".join(f"{SHORT[v]} 실패 {int((g < FAIL_THRESHOLD).sum())}/{len(g)} 완주율 {g.mean():.1%}"
                         for v, g in zip(MAIN, groups))
        kw = stats.kruskal(*groups) if all(len(g) > 1 for g in groups) and np.ptp(np.concatenate(groups)) > 0 else None
        lines.append(f"- {suite}: {desc}" + (f" | Kruskal-Wallis p={kw.pvalue:.3g}" if kw else ""))
        for v1_, v2_ in combinations(MAIN, 2):
            g1, g2 = s[s.variant == v1_], s[s.variant == v2_]
            f1, f2 = int(g1.failed_model.sum()), int(g2.failed_model.sum())
            if f1 + f2 == 0:
                continue
            fisher = stats.fisher_exact([[f1, len(g1) - f1], [f2, len(g2) - f2]])
            mw = stats.mannwhitneyu(g1["goal"], g2["goal"])
            lines.append(f"    {SHORT[v1_]} vs {SHORT[v2_]}: 실패 모델 {f1}/{len(g1)} vs {f2}/{len(g2)} "
                         f"Fisher p={fisher.pvalue:.3g}, 완주율 Mann-Whitney p={mw.pvalue:.3g}")

    # (2) 지형 무작위화 효과: 같은 알고리즘·같은 학습 seed끼리 짝지어 비교
    lines.append("\n## (2) 지형 무작위화 효과 (같은 알고리즘·학습 seed 짝 비교, random − v1)")
    pm = per_model[per_model.variant.isin(MAIN)]
    for suite in SUITES:
        for v in MAIN:
            a_ = pm[(pm.regime == "v1") & (pm.variant == v) & (pm.suite == suite)].set_index("seed")
            b_ = pm[(pm.regime == "random") & (pm.variant == v) & (pm.suite == suite)].set_index("seed")
            common = a_.index.intersection(b_.index)
            if len(common) < 2:
                continue
            dg = b_.loc[common, "goal"] - a_.loc[common, "goal"]
            dr = b_.loc[common, "ret"] - a_.loc[common, "ret"]
            p_g = stats.wilcoxon(dg).pvalue if np.any(dg != 0) else 1.0
            p_r = stats.wilcoxon(dr).pvalue if np.any(dr != 0) else 1.0
            lines.append(f"- {suite} {SHORT[v]} (n={len(common)}): 완주율 {a_.loc[common,'goal'].mean():.1%} → "
                         f"{b_.loc[common,'goal'].mean():.1%} (Wilcoxon p={p_g:.3g}), 보상 차이 {dr.mean():+.1f} "
                         f"(p={p_r:.3g}), 실패 모델 {int(a_.loc[common,'failed_model'].sum())} → "
                         f"{int(b_.loc[common,'failed_model'].sum())}")

    # (3) 기준선·이전 실험 모델
    lines.append("\n## (3) 기준선과 1~3차 모델 (완주율)")
    other = summary[~summary.regime.isin(["v1", "random"])]
    if not other.empty:
        tab = other.pivot_table(index=["regime", "variant"], columns="suite", values="goal_mean").reindex(columns=SUITES)
        lines.append(tab.map(lambda v: f"{v:.0%}" if pd.notna(v) else "-").to_string())
    report = "\n".join(lines)
    (out / "stats_report.txt").write_text(report, encoding="utf-8")
    print(report)

    # 그림 1: 묶음별 완주율 (학습 방식 × 알고리즘), 오차막대 = 모델 간 95% bootstrap CI
    fig, ax = plt.subplots(figsize=(12, 5))
    combos = [(r, v) for r in ["v1", "random"] for v in MAIN]
    colors = {"DQN": "#5b8def", "Double_DQN": "#36b37e", "Dueling_Double_DQN": "#f5a623"}
    width = 0.13
    for i, (r, v) in enumerate(combos):
        s = summary[(summary.regime == r) & (summary.variant == v)].set_index("suite").reindex(SUITES)
        xs = np.arange(len(SUITES)) + (i - len(combos) / 2 + 0.5) * width
        if s["goal_mean"].isna().all():
            continue
        err = np.vstack([s.goal_mean - s.goal_ci_low, s.goal_ci_high - s.goal_mean]) * 100
        ax.bar(xs, s.goal_mean * 100, width, yerr=err, capsize=2, color=colors[v],
               hatch="" if r == "v1" else "//", edgecolor="k", linewidth=0.4,
               label=f"{SHORT[v]} trained on {'v1' if r == 'v1' else 'random terrains'}")
    base = summary[summary.regime == "baseline"]
    for _, b in base.iterrows():
        i = SUITES.index(b.suite)
        ax.hlines(b.goal_mean * 100, i - 0.45, i + 0.45, colors="k",
                  linestyles="--" if b.variant == "Always_straight" else ":", lw=1)
    ax.set_xticks(range(len(SUITES)), [SUITE_LABEL[s] for s in SUITES])
    ax.set_ylabel("Completion rate (%)  [200 steps + 6 m]")
    ax.set_ylim(0, 105)
    ax.set_title("Completion by test suite (bars: mean over trained models, 95% CI; dashed: always-straight, dotted: random policy)")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "completion_by_suite.png", dpi=160)

    # 그림 2: 모델별 완주율 분포 (v2, steep)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    rng = np.random.default_rng(0)
    for ax, suite in zip(axes, ["v2", "steep"]):
        for i, (r, v) in enumerate(combos):
            s = per_model[(per_model.regime == r) & (per_model.variant == v) & (per_model.suite == suite)]
            if s.empty:
                continue
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s.goal * 100, s=22, color=colors[v],
                       marker="o" if r == "v1" else "^", edgecolor="k", linewidth=0.3)
            ax.hlines(s.goal.mean() * 100, i - 0.3, i + 0.3, color="k")
        ax.set_xticks(range(len(combos)), [f"{SHORT[v]}\n{'v1' if r == 'v1' else 'rand'}" for r, v in combos])
        ax.set_title(f"Per-model completion: {SUITE_LABEL[suite]}")
        ax.axhline(FAIL_THRESHOLD * 100, color="r", ls=":", lw=1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Completion rate (%)")
    fig.tight_layout()
    fig.savefig(out / "per_model_completion.png", dpi=160)
    print("저장:", out)


if __name__ == "__main__":
    main()
