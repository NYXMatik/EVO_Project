"""
Statistical analysis and plots of an experiment produced by :mod:`ca_evolution.experiment`.

Usage::

    python -m ca_evolution.analysis results/main

Writes ``summary.md`` and PNG figures into the results directory.
"""

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import stats

from ca_evolution.algorithms.pareto import hypervolume_2d, non_dominated_mask
from ca_evolution.ca import space_time
from ca_evolution.experiment import test_set
from ca_evolution.rules import from_hex, reference_rules
from ca_evolution.task import DensityClassification


@dataclass
class Run:
    method: str
    algorithm: str
    seed: int
    test_accuracy: float
    test_class_accuracies: tuple[float, float]
    champion_hex: str
    history: list[dict]
    validation_errors: NDArray[np.float64]
    test_correct: NDArray[np.bool_]

    @property
    def hypervolume(self) -> float:
        return hypervolume_2d(self.validation_errors)


def load_runs(directory: Path) -> dict[str, list[Run]]:
    runs: dict[str, list[Run]] = {}
    for path in sorted(directory.glob("*/seed_*.json")):
        summary = json.loads(path.read_text())
        arrays = np.load(path.with_suffix(".npz"))
        n_test = summary["config"]["test_size"]
        runs.setdefault(summary["method"], []).append(
            Run(
                method=summary["method"],
                algorithm=summary["algorithm"],
                seed=summary["seed"],
                test_accuracy=summary["champion_test_accuracy"],
                test_class_accuracies=tuple(summary["champion_test_class_accuracies"]),
                champion_hex=summary["champion_hex"],
                history=summary["history"],
                validation_errors=arrays["validation_errors"],
                test_correct=np.unpackbits(arrays["test_correct"])[:n_test].astype(bool),
            )
        )
    return runs


def vargha_delaney_a12(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Probability that a random value from ``x`` is larger than one from ``y`` (ties count 1/2)."""
    greater = (x[:, None] > y[None, :]).sum()
    equal = (x[:, None] == y[None, :]).sum()
    return float((greater + 0.5 * equal) / (len(x) * len(y)))


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def sign_test(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[int, int, float]:
    """Paired sign test: (wins of x, wins of y, two-sided p-value); ties are dropped."""
    wins_x = int((x > y).sum())
    wins_y = int((y > x).sum())
    if wins_x + wins_y == 0:
        return wins_x, wins_y, 1.0
    return wins_x, wins_y, float(stats.binomtest(wins_x, wins_x + wins_y, 0.5).pvalue)


def statistics_section(runs: dict[str, list[Run]]) -> list[str]:
    names = {m: rs[0].algorithm for m, rs in runs.items()}
    accuracy = {m: np.array([r.test_accuracy for r in rs]) for m, rs in runs.items()}
    by_seed = {m: {r.seed: r.test_accuracy for r in rs} for m, rs in runs.items()}
    lines = ["## Statistical tests (champion test accuracy)", ""]

    if len(runs) >= 3:
        h, p = stats.kruskal(*accuracy.values())
        lines += [f"Kruskal-Wallis over all methods: H = {h:.3f}, p = {p:.4g}", ""]

    pairs = list(itertools.combinations(runs, 2))
    if not pairs:
        return lines
    mw_p = [float(stats.mannwhitneyu(accuracy[a], accuracy[b], alternative="two-sided").pvalue) for a, b in pairs]
    mw_adjusted = holm(mw_p)

    lines += [
        "Independent samples: Mann-Whitney U (two-sided, Holm-corrected) and the Vargha-Delaney A12 effect size "
        "(A12 = P(first > second); 0.5 = no effect, >0.64 medium, >0.71 large).",
        "Paired by seed (same initial population and validation set): sign test and Wilcoxon signed-rank.",
        "",
        "| comparison | A12 | Mann-Whitney p (Holm) | sign test wins | sign test p | Wilcoxon p |",
        "|---|---|---|---|---|---|",
    ]
    for (a, b), p_adjusted in zip(pairs, mw_adjusted, strict=True):
        common = sorted(set(by_seed[a]) & set(by_seed[b]))
        xa = np.array([by_seed[a][s] for s in common])
        xb = np.array([by_seed[b][s] for s in common])
        wins_a, wins_b, p_sign = sign_test(xa, xb)
        differences = xa - xb
        p_wilcoxon = float(stats.wilcoxon(xa, xb).pvalue) if np.any(differences != 0) else 1.0
        lines.append(
            f"| {names[a]} vs {names[b]} | {vargha_delaney_a12(accuracy[a], accuracy[b]):.3f} | {p_adjusted:.4g} "
            f"| {wins_a}:{wins_b} | {p_sign:.4g} | {p_wilcoxon:.4g} |"
        )

    lines += ["", "## Best champions compared on the same test configurations (paired sign test, McNemar-style)", ""]
    lines += ["| comparison | configs only first solves | only second solves | p |", "|---|---|---|---|"]
    best = {m: max(rs, key=lambda r: r.test_accuracy) for m, rs in runs.items()}
    for a, b in pairs:
        only_a = int((best[a].test_correct & ~best[b].test_correct).sum())
        only_b = int((best[b].test_correct & ~best[a].test_correct).sum())
        p = float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
        lines.append(f"| best {names[a]} vs best {names[b]} | {only_a} | {only_b} | {p:.4g} |")
    return lines


def summary_section(runs: dict[str, list[Run]], baselines: dict[str, float], threshold: float) -> list[str]:
    lines = [
        "## Summary",
        "",
        f"Test accuracy of each run's champion; 'escaped' = runs whose champion beats {threshold:.2f}, "
        "i.e. did not get stuck at a trivial ~0.5 'always the same answer' rule.",
        "",
        "| method | runs | mean ± std | median | best | escaped | mean final hypervolume (validation) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rs in runs.values():
        acc = np.array([r.test_accuracy for r in rs])
        hv = np.array([r.hypervolume for r in rs])
        lines.append(
            f"| {rs[0].algorithm} | {len(rs)} | {acc.mean():.4f} ± {acc.std(ddof=1) if len(acc) > 1 else 0:.4f} "
            f"| {np.median(acc):.4f} | {acc.max():.4f} | {(acc > threshold).sum()}/{len(acc)} | {hv.mean():.4f} |"
        )
    lines += ["", "Reference (hand-designed) rules on the same test set:", ""]
    lines += [f"- {name}: {value:.4f}" for name, value in baselines.items()]
    lines += ["", "Best champion of each method (hex, Mitchell et al. convention):", ""]
    for rs in runs.values():
        best = max(rs, key=lambda r: r.test_accuracy)
        lines.append(f"- {best.algorithm} (seed {best.seed}, {best.test_accuracy:.4f}): `{best.champion_hex}`")
    return lines


def plot_boxplot(runs: dict[str, list[Run]], baselines: dict[str, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.2 * len(runs) + 3, 4.5))
    labels = [rs[0].algorithm for rs in runs.values()]
    data = [[r.test_accuracy for r in rs] for rs in runs.values()]
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.tick_params(axis="x", labelrotation=20)
    for i, values in enumerate(data, start=1):
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, s=12, alpha=0.6, color="tab:blue")
    if "GKL" in baselines:
        ax.axhline(baselines["GKL"], ls="--", color="tab:red", label=f"GKL ({baselines['GKL']:.3f})")
        ax.legend(loc="lower right")
    ax.set_ylabel("champion test accuracy")
    ax.set_title("Density classification: champions of independent runs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(runs: dict[str, list[Run]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rs in runs.values():
        budget = max(h["evaluations"] for r in rs for h in r.history)
        grid = np.linspace(0, budget, 200)
        curves = []
        for r in rs:
            x = np.array([h["evaluations"] for h in r.history])
            key = "monitor_accuracy" if "monitor_accuracy" in r.history[0] else "best_accuracy"
            y = np.maximum.accumulate(np.array([h[key] for h in r.history]))
            curves.append(np.interp(grid, x, y, left=np.nan))
        curves_array = np.array(curves)
        median = np.nanmedian(curves_array, axis=0)
        low, high = np.nanpercentile(curves_array, [25, 75], axis=0)
        (line,) = ax.plot(grid, median, label=rs[0].algorithm)
        ax.fill_between(grid, low, high, alpha=0.2, color=line.get_color())
    ax.set_xlabel("rule evaluations")
    ax.set_ylabel("best-so-far accuracy of the leading rule\non a fixed set of unbiased configurations")
    ax.set_title("Convergence (median and interquartile range over runs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fronts(runs: dict[str, list[Run]], baselines_classes: dict[str, tuple[float, float]], path: Path) -> None:
    """Objective space: accuracy on majority-0 vs majority-1 configurations (both maximized)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for rs in runs.values():
        median_run = sorted(rs, key=lambda r: r.test_accuracy)[len(rs) // 2]
        points = 1 - median_run.validation_errors
        front = points[non_dominated_mask(median_run.validation_errors)]
        axes[0].scatter(points[:, 0], points[:, 1], s=8, alpha=0.3)
        order = np.argsort(front[:, 0])
        axes[0].plot(front[order, 0], front[order, 1], "o-", ms=4, label=f"{rs[0].algorithm} (median run)")
        champions = np.array([r.test_class_accuracies for r in rs])
        axes[1].scatter(champions[:, 0], champions[:, 1], s=18, alpha=0.7, label=rs[0].algorithm)
    for name, (a0, a1) in baselines_classes.items():
        for ax in axes:
            ax.scatter([a0], [a1], marker="*", s=150, color="black")
            ax.annotate(name, (a0, a1), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[0].set_title("Final populations on the validation set")
    axes[1].set_title("Champions of all runs on the test set")
    for ax in axes:
        ax.set_xlabel("accuracy on majority-0 configurations")
        ax.set_ylabel("accuracy on majority-1 configurations")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_space_time(runs: dict[str, list[Run]], task: DensityClassification, path: Path) -> None:
    rng = np.random.default_rng(3)
    while True:  # an initial state with a slight majority of ones: a hard case
        initial = (rng.random(task.n_cells) < 0.5).astype(np.uint8)
        if task.n_cells // 2 + 1 <= initial.sum() <= task.n_cells // 2 + 6:
            break
    panels = {"GKL (hand-designed)": reference_rules(task.radius).get("GKL")}
    for rs in runs.values():
        best = max(rs, key=lambda r: r.test_accuracy)
        panels[f"best {best.algorithm} ({best.test_accuracy:.3f})"] = from_hex(best.champion_hex)
    panels = {k: v for k, v in panels.items() if v is not None}

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 5))
    for ax, (title, rule) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        ax.imshow(space_time(rule, initial, task.n_steps, task.radius), cmap="Greys", aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("cell")
        ax.set_ylabel("time")
    fig.suptitle(f"Space-time diagrams; initial density {initial.mean():.3f} (correct answer: all ones)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--escape-threshold", type=float, default=0.55)
    args = parser.parse_args()

    runs = load_runs(args.results)
    if not runs:
        raise SystemExit(f"no runs found in {args.results}")
    first_json = json.loads(next(args.results.glob("*/seed_*.json")).read_text())["config"]
    task = DensityClassification(n_cells=first_json["n_cells"], radius=first_json["radius"])
    test = test_set(task, first_json["test_size"])

    baseline_evaluations = {name: task.evaluate(rule, test) for name, rule in reference_rules(task.radius).items()}
    baselines = {name: float(e.accuracy[0]) for name, e in baseline_evaluations.items()}
    baselines_classes = {name: tuple(e.class_accuracies[0]) for name, e in baseline_evaluations.items()}

    lines = [
        "# Results",
        "",
        f"Configuration: {json.dumps(first_json)}",
        "",
        *summary_section(runs, baselines, args.escape_threshold),
        "",
        *statistics_section(runs),
        "",
        "## Figures",
        "",
        "![accuracy](accuracy_boxplot.png)",
        "![convergence](convergence.png)",
        "![objective space](objective_space.png)",
        "![space-time](space_time.png)",
    ]
    (args.results / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    plot_boxplot(runs, baselines, args.results / "accuracy_boxplot.png")
    plot_convergence(runs, args.results / "convergence.png")
    plot_fronts(runs, baselines_classes, args.results / "objective_space.png")
    plot_space_time(runs, task, args.results / "space_time.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
