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
from dpcache.examples import counterexample_cost, hand_example_cost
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
    """运行手算例子与反例。"""
    results = {}
    for name, builder in (("hand", hand_example_cost), ("counterexample", counterexample_cost)):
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
        exact_equals_brute = 0
        for _ in range(trials):
            cost = generator(T, rng)
            paper = select_key_steps_paper(cost, T, K, M)
            exact = select_key_steps_exact(cost, T, K, M)
            brute = brute_force_schedule(cost, T, K, M)
            if abs(exact.cost - brute.cost) < 1e-9:
                exact_equals_brute += 1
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
            "exact_equals_brute": exact_equals_brute,
        }
    return results


def run_synthetic():
    """运行合成轨迹实验。"""
    T, K, M = 13, 6, 2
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


def run_synthetic_sweep(trials=20, T=13, K=6, M=2):
    """在多个合成校准集上比较固定调度、贪心与两种动态规划。"""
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
        row["brute"] = brute_force_schedule(cost, T, K, M).cost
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
        "exact_equals_brute": sum(abs(row["exact"] - row["brute"]) < 1e-9 for row in rows),
    }


def measure_runtime(method, cost, T, K, M, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        method(cost, T, K, M)
        times.append(time.perf_counter() - start)
    times.sort()
    return times[len(times) // 2]


def run_scaling_T():
    """测量固定 K 时两种动态规划的运行时间。"""
    rng = np.random.default_rng(2026)
    rows = []
    K, M = 6, 3
    Ts = (60, 72, 86, 103, 123, 148, 178, 213, 256, 300)
    for T in Ts:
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
    T, M = 200, 3
    cost = random_monotone_cost(T, rng)
    for K in range(14, 26):
        rows.append({
            "T": T,
            "K": K,
            "M": M,
            "paper_seconds": measure_runtime(select_key_steps_paper, cost, T, K, M),
            "exact_seconds": measure_runtime(select_key_steps_exact, cost, T, K, M),
        })
    return rows


def plot_runtime_scaling(rows_T, rows_K, path):
    """绘制运行时间随 T 与随 K 的变化。"""
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    specs = (
        (axes[0], rows_T, "T"),
        (axes[1], rows_K, "K"),
    )
    for ax, rows, axis_name in specs:
        x = np.array([row[axis_name] for row in rows], dtype=float)
        paper = np.array([row["paper_seconds"] for row in rows], dtype=float) * 1000.0
        exact = np.array([row["exact_seconds"] for row in rows], dtype=float) * 1000.0
        ax.loglog(x, paper, "o-", label="DPCache")
        ax.loglog(x, exact, "s-", label="exact DP")
        ax.set_xlabel("T ($K=6$)" if axis_name == "T" else "K ($T=200$)")
        if axis_name == "T":
            ax.set_xticks([60, 100, 150, 200, 300])
            ax.set_xticklabels(["60", "100", "150", "200", "300"])
        else:
            ax.set_xticks([14, 16, 18, 20, 22, 24])
            ax.set_xticklabels(["14", "16", "18", "20", "22", "24"])
        ax.tick_params(which="minor", bottom=False)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("time (ms)")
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
    """绘制各方法相对精确动态规划的代价分布。"""
    names = ("uniform", "greedy", "paper", "exact")
    labels = ["uniform", "greedy", "DPCache", "exact DP"]
    colors = ["#8e44ad", "#e67e22", "#c0392b", "#2980b9"]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(6.8, 3.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.06)
    ax_left = fig.add_subplot(grid[0])
    ax_right = fig.add_subplot(grid[1], sharey=ax_left)
    exact = np.array([row["exact"] for row in sweep["rows"]], dtype=float)
    for row_index, (name, label, color) in enumerate(zip(names, labels, colors)):
        values = np.array([row[name] for row in sweep["rows"]], dtype=float)
        ratios = values / exact
        offsets = rng.uniform(-0.13, 0.13, size=len(ratios))
        for ax in (ax_left, ax_right):
            ax.scatter(
                ratios,
                row_index + offsets,
                s=24,
                color=color,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
            ax.scatter(
                [float(np.mean(ratios))],
                [row_index],
                marker="D",
                s=52,
                color=color,
                edgecolors="#222222",
                linewidths=0.6,
                zorder=4,
            )
    ax_left.axvline(1.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
    ax_left.set_xlim(0.995, 1.115)
    ax_left.set_xticks([1.0, 1.02, 1.04, 1.06, 1.08, 1.10])
    ax_left.set_xticklabels(["1.00", "1.02", "1.04", "1.06", "1.08", "1.10"])
    ax_right.set_xlim(1.66, 2.08)
    ax_right.set_xticks([1.7, 1.8, 1.9, 2.0])
    ax_left.set_ylim(len(names) - 0.55, -0.55)
    ax_left.set_yticks(
        range(len(names)),
        [f"{label}  {sweep['means'][name]:.2f}" for name, label in zip(names, labels)],
        fontsize=8,
    )
    ax_left.tick_params(axis="y", length=0, pad=6)
    ax_left.tick_params(axis="x", labelsize=7)
    ax_right.tick_params(axis="x", labelsize=7)
    ax_right.tick_params(axis="y", left=False, labelleft=False)
    ax_left.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax_right.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax_left.set_title("near-optimal region", fontsize=8, pad=4)
    ax_right.set_title("greedy", fontsize=8, pad=4)
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    break_size = 0.018
    for ax, side in ((ax_left, 1.0), (ax_right, 0.0)):
        kwargs = {"transform": ax.transAxes, "color": "#222222", "clip_on": False, "linewidth": 0.8}
        ax.plot((side - break_size, side + break_size), (-break_size, break_size), **kwargs)
        ax.plot((side - break_size, side + break_size), (1 - break_size, 1 + break_size), **kwargs)
    fig.supxlabel("cost / exact cost", fontsize=8, y=0.02)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.9, bottom=0.17)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_synthetic_schedule(cost, methods, T, path):
    """绘制各方法的关键步位置与各段代价。"""
    names = ("uniform", "greedy", "paper", "exact", "brute")
    labels = ["uniform", "greedy", "DPCache", "exact DP", "brute force"]
    colors = ["#8e44ad", "#e67e22", "#c0392b", "#2980b9", "#27ae60"]
    fig = plt.figure(figsize=(7.2, 3.0))
    ax = fig.add_subplot(111)
    for row_index, (name, label, color) in enumerate(zip(names, labels, colors)):
        steps = methods[name]["steps"]
        ax.plot([0, T], [row_index, row_index], color="#d5d5d5", linewidth=1.0, zorder=1)
        for index in range(1, len(steps)):
            i, j = steps[index - 1], steps[index]
            k = steps[index + 1] if index + 1 < len(steps) else 0
            ax.plot(
                [k, j],
                [row_index, row_index],
                color=color,
                linewidth=6.0,
                alpha=0.45,
                solid_capstyle="butt",
                zorder=2,
            )
            ax.text(
                (k + j) / 2,
                row_index,
                f"{cost[i, j, k]:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="#222222",
                zorder=4,
            )
        ax.scatter(
            steps,
            [row_index] * len(steps),
            s=34,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
    ax.set_xlim(T + 0.5, -0.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(
        range(len(names)),
        [f"{label}  {methods[name]['cost']:.2f}" for name, label in zip(names, labels)],
        fontsize=8,
    )
    ax.set_xlabel("timestep", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.95, bottom=0.17)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = {
        "examples": run_examples(),
        "baseline_sweep": run_synthetic_sweep(),
        "small_sweeps": {
            "T7": run_synthetic_sweep(trials=100, T=7, K=4, M=2),
            "T8": run_synthetic_sweep(trials=100, T=8, K=4, M=2),
        },
        "stress": run_stress_test(),
    }
    synthetic, cost, _ = run_synthetic()
    summary["synthetic"] = synthetic
    summary["scaling_T"] = run_scaling_T()
    summary["scaling_K"] = run_scaling_K()
    with open(RESULTS / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    plot_runtime_scaling(summary["scaling_T"], summary["scaling_K"], FIGURES / "runtime_scaling.png")
    plot_failure_rates(summary["stress"], FIGURES / "failure_rates.png")
    plot_baseline_comparison(summary["baseline_sweep"], FIGURES / "baseline_comparison.png")
    plot_synthetic_schedule(
        cost,
        summary["synthetic"]["methods"],
        summary["synthetic"]["T"],
        FIGURES / "synthetic_schedule.png",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
