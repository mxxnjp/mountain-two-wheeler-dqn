"""7차 재분석: 첫 언덕의 최대 경사와 실패의 관계, 실패 모델 수 검정의 검정력.

재학습 없이 results/ 의 평가 결과와 학습 로그만 사용한다.
python analyze_first_hill.py [--report-figures ../../../report/figures]

출력 (results/first_hill/)
- first_hill.csv          : 테스트 지형별 첫 언덕 최대 경사와 학습 방식별 실패율
- train_slopes.npy        : 무작위화 학습에서 실제로 나온 지형의 첫 언덕 최대 경사
- exp7_first_hill.png     : 경사-실패율 산점도 + 학습 지형 분포
- exp7_power.png          : seed 수에 따른 Fisher 검정 검정력 (모의실험)
- summary.txt             : 백분위수, v1/v2 위치, 순위 상관
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

import rough_road as rr

# terrain_env.py와 같은 값. terrain_env는 차량 환경(MuJoCo)까지 불러오므로 지형 계산만 여기서 따로 한다.
TRAIN_TERRAIN_SALT = 1_234_567
EVAL_RANDOM_BASE = 9_000_000
EVAL_STEEP_BASE = 8_000_000


def resolve(spec):
    if spec in rr.PRESETS:
        return dict(rr.PRESETS[spec])
    kind, k = spec.split(":")
    if kind == "random":
        return rr.sample_params(np.random.default_rng(EVAL_RANDOM_BASE + int(k)))
    return rr.sample_params(np.random.default_rng(EVAL_STEEP_BASE + int(k)), hill=rr.STEEP_HILL_HEIGHT)


EXP8 = Path(__file__).resolve().parents[1]
RES = EXP8 / "results"
MAIN = ["DQN", "Double_DQN", "Dueling_Double_DQN"]
XS = np.linspace(0.0, 2.0, 2001)


def first_hill(p):
    """차선 중앙(y=0)에서 x=0.3~1.6 m 구간의 최대 경사, 그 위치, 상승 높이."""
    z = rr.terrain_height(XS, np.zeros_like(XS), p)
    s = np.gradient(z, XS)
    m = (XS >= 0.3) & (XS <= 1.6)
    i = np.argmax(np.where(m, s, -np.inf))
    return float(s[i]), float(XS[i]), float(z[XS <= 1.6].max() - z[XS <= 0.3].max())


def analyze(out):
    # 무작위화 학습에서 실제로 쓰인 지형: 에피소드 reset seed = 학습 seed * 1e6 + episode
    slopes = []
    for f in sorted((RES / "models_random/logs").glob("*_train.csv")):
        t = pd.read_csv(f)
        for seed, ep in zip(t.seed, t.episode):
            p = rr.sample_params(np.random.default_rng([TRAIN_TERRAIN_SALT, int(seed) * 1_000_000 + int(ep)]))
            slopes.append(first_hill(p)[0])
    train = np.array(slopes)

    specs = ["v1", "v2"] + [f"random:{k}" for k in range(30)] + [f"steep:{k}" for k in range(20)]
    terr = pd.DataFrame([(s, *first_hill(resolve(s))) for s in specs],
                        columns=["terrain", "max_slope", "x_at_max", "rise"])

    d = pd.concat([pd.read_csv(f) for f in sorted((RES / "eval").glob("test_detail*.csv"))])
    d = d[d.regime.isin(["v1", "random"]) & d.variant.isin(MAIN)]
    fr = (d.groupby(["terrain", "regime"])
          .agg(fail=("success", lambda x: 1 - x.mean()), n=("success", "size")).reset_index())
    m = fr.merge(terr, on="terrain")
    m.to_csv(out / "first_hill.csv", index=False)
    np.save(out / "train_slopes.npy", train)

    lines = [f"무작위화 학습 에피소드 수: {len(train)}"]
    lines += [f"  첫 언덕 최대 경사 p{q}: {np.percentile(train, q):.3f}" for q in [10, 25, 50, 75, 90, 95, 99]]
    for name in ["v1", "v2"]:
        s = terr.set_index("terrain").loc[name, "max_slope"]
        lines.append(f"{name}: 최대 경사 {s:.3f}, 이보다 가파른 학습 에피소드 {(train >= s).mean():.1%}")
    for reg in ["v1", "random"]:
        for suite in ["random", "steep"]:
            mm = m[(m.regime == reg) & m.terrain.str.startswith(suite)]
            r = spearmanr(mm.max_slope, mm.fail)
            lines.append(f"학습={reg}, 묶음={suite}: Spearman(최대 경사, 실패율) = {r.correlation:.2f} (p={r.pvalue:.3g})")
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return m, train


def plot_first_hill(m, train, path):
    v1s = m[m.terrain == "v1"].max_slope.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    style = {"v1": dict(color="#5b8def", marker="o", label="trained on v1 (60 models)"),
             "random": dict(color="#f5a623", marker="^", label="trained on random terrains (30 models)")}
    for reg, st in style.items():
        s = m[(m.regime == reg) & ~m.terrain.isin(["v1", "v2"])]
        steep = s.terrain.str.startswith("steep")
        ax.scatter(s.max_slope[~steep], s.fail[~steep] * 100, s=22, edgecolor="k", linewidth=0.3, **st)
        ax.scatter(s.max_slope[steep], s.fail[steep] * 100, s=22, edgecolor=st["color"], facecolor="none",
                   marker=st["marker"], linewidth=1.0)
        for name in ["v1", "v2"]:
            r = m[(m.regime == reg) & (m.terrain == name)].iloc[0]
            ax.scatter(r.max_slope, r.fail * 100, s=90, color=st["color"], marker="*", edgecolor="k",
                       linewidth=0.5, zorder=5)
            ax.annotate(name, (r.max_slope, r.fail * 100), xytext=(-18 if name == "v1" else 6, 6),
                        textcoords="offset points", fontsize=8)
    ax.axvline(v1s, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Max slope of the first hill (x = 0.3-1.6 m)")
    ax.set_ylabel("Failure rate of runs (%)")
    ax.set_title("Failure vs first-hill steepness (filled: random, hollow: steep, star: v1/v2)", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(train, bins=40, color="#f5a623", alpha=0.8, edgecolor="k", linewidth=0.3)
    ax.axvline(v1s, color="k", ls="--", lw=1)
    share = (train >= v1s).mean() * 100
    ax.text(v1s + 0.005, ax.get_ylim()[1] * 0.85, f"v1 = {v1s:.2f}\n{share:.0f}% of training\nepisodes this steep",
            fontsize=8)
    ax.set_xlabel("Max slope of the first hill")
    ax.set_ylabel("Training episodes")
    ax.set_title(f"Terrains seen in randomized training (n={len(train)})", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=170)


def plot_power(path, sims=2000):
    rng = np.random.default_rng(0)
    ns = [5, 10, 20, 30, 40, 60, 80, 100, 150]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for p1, p2, c in [(0.10, 0.0, "#5b8def"), (0.10, 0.02, "#36b37e"), (0.20, 0.05, "#f5a623")]:
        pw = []
        for n in ns:
            a, b = rng.binomial(n, p1, sims), rng.binomial(n, p2, sims)
            pw.append(np.mean([fisher_exact([[x, n - x], [y, n - y]])[1] < 0.05 for x, y in zip(a, b)]) * 100)
        ax.plot(ns, pw, "o-", color=c, ms=4, label=f"failure rate {p1:.0%} vs {p2:.0%}")
        print(f"power {p1:.0%} vs {p2:.0%}: " + ", ".join(f"n={n}: {v:.0f}%" for n, v in zip(ns, pw)))
    ax.axhline(80, color="gray", ls=":", lw=1)
    ax.axvline(20, color="r", ls="--", lw=0.8)
    ax.text(22, 50, "this study (20)", color="r", fontsize=8)
    ax.set_xlabel("Trained models per algorithm")
    ax.set_ylabel("Power of Fisher test (%)")
    ax.set_ylim(0, 102)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=170)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "first_hill"))
    ap.add_argument("--report-figures", default=None, help="그림을 보고서 figures/ 폴더에도 복사")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    m, train = analyze(out)
    plot_first_hill(m, train, out / "exp7_first_hill.png")
    plot_power(out / "exp7_power.png")
    if a.report_figures:
        for name in ["exp7_first_hill.png", "exp7_power.png"]:
            shutil.copy(out / name, Path(a.report_figures) / name)
        shutil.copy(RES / "terrain_examples.png", Path(a.report_figures) / "exp7_terrain_examples.png")
    print("저장:", out)


if __name__ == "__main__":
    main()
