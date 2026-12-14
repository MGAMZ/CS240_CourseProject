import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dpcache.baselines import brute_force_schedule, greedy_schedule, uniform_schedule
from dpcache.cost import build_cost_tensor, linear_predictor
from dpcache.dp import select_key_steps_exact, select_key_steps_paper
from dpcache.examples import counterexample_cost, readme_example_cost
from dpcache.synthetic import make_calibration_set

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def schedule_dict(schedule):
    return {"steps": schedule.steps, "cost": schedule.cost}


def random_uniform_cost(T, rng):
    cost = np.full((T + 1, T + 1, T + 1), np.inf)
    for i in range(T + 1):
        for j in range(i):
            for k in range(j):
                cost[i, j, k] = float(rng.random())
    return cost


def random_monotone_cost(T, rng):
    cost = np.full((T + 1, T + 1, T + 1), np.inf)
    for i in range(T + 1):
        for j in range(i):
            acc = 0.0
            for k in range(j - 1, -1, -1):
                acc += float(rng.random())
                cost[i, j, k] = acc
    return cost


def run_examples():
    """运行 README 例子与反例。"""
    results = {}
    for name, builder in (("readme", readme_example_cost), ("counterexample", counterexample_cost)):
        cost, T, K, M = builder()
        entry = {}
        for method_name, method in (
            ("uniform", uniform_schedule),
            ("greedy", greedy_schedule),
            ("paper", select_key_steps_paper),
            ("exact", select_key_steps_exact),
            ("brute", brute_force_schedule),
        ):
            entry[method_name] = schedule_dict(method(cost, T, K, M))
        results[name] = entry
    return results


def run_stress_test(trials=1000):
    """统计论文动态规划与精确动态规划的差异。"""
    rng = np.random.default_rng(2026)
    T, K, M = 6, 4, 2
    results = {}
    for name, generator in (("arbitrary", random_uniform_cost), ("monotone", random_monotone_cost)):
        failures = 0
        gaps = []
        for _ in range(trials):
            cost = generator(T, rng)
            paper = select_key_steps_paper(cost, T, K, M)
            exact = select_key_steps_exact(cost, T, K, M)
            gap = paper.cost - exact.cost
            if gap > 1e-9:
                failures += 1
                gaps.append(gap)
        results[name] = {
            "trials": trials,
            "failures": failures,
            "failure_rate": failures / trials,
            "max_gap": max(gaps) if gaps else 0.0,
            "mean_gap_on_failure": float(np.mean(gaps)) if gaps else 0.0,
        }
    return results


def run_synthetic():
    """运行合成轨迹实验。"""
    T, K, M = 20, 8, 3
    features = make_calibration_set(T, dim=8, n_samples=8, seed=0)
    start = time.perf_counter()
    cost = build_cost_tensor(features, linear_predictor)
    build_seconds = time.perf_counter() - start
    entry = {"T": T, "K": K, "M": M, "cost_tensor_seconds": build_seconds, "methods": {}}
    for method_name, method in (
        ("uniform", uniform_schedule),
        ("greedy", greedy_schedule),
        ("paper", select_key_steps_paper),
        ("exact", select_key_steps_exact),
        ("brute", brute_force_schedule),
    ):
        entry["methods"][method_name] = schedule_dict(method(cost, T, K, M))
    return entry, cost, features


def run_baseline_sweep(trials=20):
    """在多个合成轨迹上比较固定调度、贪心与两种动态规划。"""
    T, K, M = 20, 8, 3
    rows = []
    for seed in range(trials):
        features = make_calibration_set(T, dim=8, n_samples=8, seed=seed)
        cost = build_cost_tensor(features, linear_predictor)
        row = {"seed": seed}
        for method_name, method in (
            ("uniform", uniform_schedule),
            ("greedy", greedy_schedule),
            ("paper", select_key_steps_paper),
            ("exact", select_key_steps_exact),
        ):
            row[method_name] = method(cost, T, K, M).cost
        rows.append(row)
    names = ("uniform", "greedy", "paper", "exact")
    return {
        "T": T,
        "K": K,
        "M": M,
        "trials": trials,
        "rows": rows,
        "means": {name: float(np.mean([row[name] for row in rows])) for name in names},
        "paper_better_uniform": sum(row["paper"] < row["uniform"] - 1e-9 for row in rows),
        "paper_better_greedy": sum(row["paper"] < row["greedy"] - 1e-9 for row in rows),
        "paper_equals_exact": sum(abs(row["paper"] - row["exact"]) < 1e-9 for row in rows),
    }


def measure_runtime(method, cost, T, K, M, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        method(cost, T, K, M)
        best = min(best, time.perf_counter() - start)
    return best


def run_scaling_T():
    """测量固定 K 时两种动态规划的运行时间。"""
    rng = np.random.default_rng(2026)
    rows = []
    for T in (20, 40, 80, 120):
        K, M = 10, 3
        cost = random_monotone_cost(T, rng)
        rows.append({
            "T": T,
            "K": K,
            "M": M,
            "paper_seconds": measure_runtime(select_key_steps_paper, cost, T, K, M),
            "exact_seconds": measure_runtime(select_key_steps_exact, cost, T, K, M),
        })
    return rows


def run_scaling_K():
    """测量固定 T 时两种动态规划的运行时间。"""
    rng = np.random.default_rng(2027)
    rows = []
    T, M = 80, 3
    for K in (5, 10, 20, 40):
        cost = random_monotone_cost(T, rng)
        rows.append({
            "T": T,
            "K": K,
            "M": M,
            "paper_seconds": measure_runtime(select_key_steps_paper, cost, T, K, M),
            "exact_seconds": measure_runtime(select_key_steps_exact, cost, T, K, M),
        })
    return rows


def plot_runtime_vs_T(rows, path):
    """绘制运行时间随 T 的变化。"""
    T = np.array([row["T"] for row in rows], dtype=float)
    paper = np.array([row["paper_seconds"] for row in rows], dtype=float)
    exact = np.array([row["exact_seconds"] for row in rows], dtype=float)
    paper_slope = np.polyfit(np.log(T), np.log(paper), 1)[0]
    exact_slope = np.polyfit(np.log(T), np.log(exact), 1)[0]
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.loglog(T, paper, "o-", label="paper DP")
    ax.loglog(T, exact, "s-", label="exact DP")
    ax.set_xlabel("T")
    ax.set_ylabel("time (s)")
    ax.set_title(f"slopes: paper {paper_slope:.2f}, exact {exact_slope:.2f}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_runtime_vs_K(rows, path):
    """绘制运行时间随 K 的变化。"""
    K = np.array([row["K"] for row in rows], dtype=float)
    paper = np.array([row["paper_seconds"] for row in rows], dtype=float)
    exact = np.array([row["exact_seconds"] for row in rows], dtype=float)
    paper_slope = np.polyfit(np.log(K), np.log(paper), 1)[0]
    exact_slope = np.polyfit(np.log(K), np.log(exact), 1)[0]
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.loglog(K, paper, "o-", label="paper DP")
    ax.loglog(K, exact, "s-", label="exact DP")
    ax.set_xlabel("K")
    ax.set_ylabel("time (s)")
    ax.set_title(f"slopes: paper {paper_slope:.2f}, exact {exact_slope:.2f}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_failure_rates(stress, path):
    """绘制两种代价张量上的差异比例。"""
    labels = ["arbitrary", "monotone"]
    rates = [stress[label]["failure_rate"] for label in labels]
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    bars = ax.bar(labels, rates, color=["#7f8c8d", "#2c3e50"])
    ax.set_ylabel("failure rate")
    ax.set_ylim(0.0, max(rates) * 1.25 + 1e-6)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{rate:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_baseline_comparison(sweep, path):
    """绘制多个合成轨迹上的平均代价。"""
    names = ("uniform", "greedy", "paper", "exact")
    labels = ["uniform", "greedy", "paper DP", "exact DP"]
    values = [sweep["means"][name] for name in names]
    colors = ["#8e44ad", "#e67e22", "#c0392b", "#2980b9"]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.2f}", ha="center", va="bottom")
    ax.set_ylabel("mean cost")
    ax.set_title(f"{sweep['trials']} synthetic trajectories")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_synthetic_schedule(features, methods, T, path):
    """绘制合成轨迹与各方法选出的关键步。"""
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    ax.plot(range(T + 1), features[0, :, 0], color="#2c3e50", linewidth=1.5, label="feature 0")
    styles = {
        "uniform": ("^", 6.0, "#8e44ad"),
        "greedy": ("o", 6.0, "#e67e22"),
        "paper": ("s", 7.0, "#c0392b"),
        "exact": ("D", 6.0, "#2980b9"),
        "brute": ("x", 6.0, "#27ae60"),
    }
    for name, schedule in methods.items():
        steps = schedule["steps"]
        marker, size, color = styles[name]
        ax.scatter(steps, features[0, steps, 0], marker=marker, s=size**2, color=color, label=name, zorder=3)
    ax.invert_xaxis()
    ax.set_xlabel("timestep")
    ax.set_ylabel("feature 0")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = {
        "examples": run_examples(),
        "baseline_sweep": run_baseline_sweep(),
        "stress": run_stress_test(),
    }
    synthetic, _, features = run_synthetic()
    summary["synthetic"] = synthetic
    summary["scaling_T"] = run_scaling_T()
    summary["scaling_K"] = run_scaling_K()
    with open(RESULTS / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    plot_runtime_vs_T(summary["scaling_T"], FIGURES / "runtime_vs_T.png")
    plot_runtime_vs_K(summary["scaling_K"], FIGURES / "runtime_vs_K.png")
    plot_failure_rates(summary["stress"], FIGURES / "failure_rates.png")
    plot_baseline_comparison(summary["baseline_sweep"], FIGURES / "baseline_comparison.png")
    plot_synthetic_schedule(
        features,
        summary["synthetic"]["methods"],
        summary["synthetic"]["T"],
        FIGURES / "synthetic_schedule.png",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
