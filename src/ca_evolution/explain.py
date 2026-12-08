"""
Why does a rule beat GKL? Comparison of the best evolved rules with GKL.

* accuracy as a function of the initial density (where exactly is the rule better?);
* accuracy on longer lattices (does the strategy scale, or is it tuned to N = 149?);
* the kind of mistakes (wrong uniform answer vs. no answer at all within the time limit);
* Hamming distance to GKL and its mirror image (is it a variant of GKL?);
* space-time diagrams of the same hard initial configurations;
* a paired sign test against GKL on the common test set.

Usage::

    python -m ca_evolution.explain results/main results/refined --out results/explain
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import stats

from ca_evolution.ca import UNDECIDED, classify, space_time
from ca_evolution.experiment import test_set
from ca_evolution.rules import from_hex, gkl, neighbourhoods
from ca_evolution.task import DensityClassification

Rule = NDArray[np.uint8]


def mirror(rule: Rule, radius: int = 3) -> Rule:
    """The rule with left and right swapped (an equally good rule)."""
    reversed_index = (neighbourhoods(radius)[:, ::-1] * (1 << np.arange(2 * radius, -1, -1))).sum(axis=1)
    return rule[reversed_index]


def complement(rule: Rule) -> Rule:
    """The rule with 0 and 1 swapped (also equally good)."""
    return (1 - rule[::-1]).astype(np.uint8)


def distance_to_gkl(rule: Rule) -> int:
    """Hamming distance to the closest of the GKL symmetry variants."""
    reference = gkl()
    variants = [reference, mirror(reference), complement(reference), complement(mirror(reference))]
    return int(min((rule != v).sum() for v in variants))


SELECTION_SEED = 77
"""Seed of the selection set: independent of the test set, the validation sets and the refinement sets."""


def collect_rules(directories: list[Path], top: int, task: DensityClassification, selection_size: int = 10000) -> dict[str, Rule]:
    """
    The best rules found in experiment or refinement directories. All candidates are ranked on one
    common, independent selection set (never on the test set), so that picking the best rule does
    not bias its test accuracy.
    """
    candidates: dict[bytes, tuple[str, Rule]] = {}
    for directory in directories:
        for path in directory.glob("*/seed_*.json"):
            s = json.loads(path.read_text())
            rule = from_hex(s["champion_hex"])
            candidates.setdefault(rule.tobytes(), (f"{s['algorithm']} (seed {s['seed']})", rule))
        for path in directory.glob("refined_*.json"):
            s = json.loads(path.read_text())
            rule = from_hex(s["refined_hex"])
            candidates.setdefault(rule.tobytes(), (f"{s['origin']} + refine", rule))
    candidates.pop(gkl().tobytes(), None)
    labels = [label for label, _ in candidates.values()]
    table = np.stack([rule for _, rule in candidates.values()])
    selection = task.sample_unbiased(selection_size, np.random.default_rng(SELECTION_SEED))
    accuracy = task.evaluate(table, selection).accuracy
    rules: dict[str, Rule] = {"GKL": gkl()}
    for index in np.argsort(-accuracy, kind="stable")[:top]:
        rules[f"{labels[index]} [selection {accuracy[index]:.3f}]"] = table[index]
    return rules


def accuracy_by_density(task: DensityClassification, rules: dict[str, Rule], per_count: int, rng: np.random.Generator):
    counts = np.arange(int(0.35 * task.n_cells), int(0.65 * task.n_cells) + 1)
    batch = task._with_counts(np.repeat(counts, per_count), rng)
    table = np.stack(list(rules.values()))
    correct = task.evaluate(table, batch).correct.reshape(len(rules), len(counts), per_count).mean(axis=2)
    return counts / task.n_cells, correct


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--top", type=int, default=3, help="how many best evolved rules to compare with GKL")
    parser.add_argument("--out", type=Path, default=Path("results/explain"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    task = DensityClassification()
    rules = collect_rules(args.results, args.top, task)
    test = test_set(task, 10000)
    outcomes = classify(np.stack(list(rules.values())), test.states, task.n_steps, task.radius)
    correct = outcomes == test.labels[None, :]
    gkl_correct = correct[0]

    lines = ["# Why do the evolved rules beat (or not) GKL?", "", "## Test set (10 000 unbiased configurations, N = 149)", ""]
    lines += [
        "| rule | accuracy | majority-0 | majority-1 | wrong uniform answer | undecided | distance to GKL | only this solves | only GKL solves | sign test p |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, (label, rule) in enumerate(rules.items()):
        acc = correct[i].mean()
        acc0 = correct[i][test.labels == 0].mean()
        acc1 = correct[i][test.labels == 1].mean()
        undecided = (outcomes[i] == UNDECIDED).mean()
        wrong = 1 - acc - undecided
        only_this = int((correct[i] & ~gkl_correct).sum())
        only_gkl = int((gkl_correct & ~correct[i]).sum())
        p = float(stats.binomtest(only_this, only_this + only_gkl, 0.5).pvalue) if only_this + only_gkl else 1.0
        lines.append(
            f"| {label} | {acc:.4f} | {acc0:.3f} | {acc1:.3f} | {wrong:.3f} | {undecided:.3f} | {distance_to_gkl(rule)} "
            f"| {only_this if i else '-'} | {only_gkl if i else '-'} | {f'{p:.3g}' if i else '-'} |"
        )
    lines += [
        "",
        "*Sign test*: on the configurations where exactly one of the two rules is right, is the rule right more often "
        "than GKL? (two-sided binomial test, H0: 50/50). *Distance to GKL*: number of differing table entries "
        "(out of 128) to the closest of GKL, its mirror image, its 0/1 complement and both. "
        f"*Selection*: the rules shown were picked among all candidates on an independent set of 10 000 unbiased "
        f"configurations (seed {SELECTION_SEED}), not on the test set, so their test accuracy is unbiased. "
        "With several rules compared to GKL, a p-value below 0.05 / (number of rules) is needed (Bonferroni).",
        "",
    ]

    densities, by_density = accuracy_by_density(task, rules, 400, np.random.default_rng(5))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, label in enumerate(rules):
        ax.plot(densities, by_density[i], "-" if i else "k--", label=label, lw=1.5)
    ax.axvline(0.5, color="grey", lw=0.5)
    ax.set_xlabel("initial density of ones")
    ax.set_ylabel("fraction classified correctly")
    ax.set_title("Accuracy as a function of the initial density (400 configurations per density)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "accuracy_by_density.png", dpi=150)
    plt.close(fig)
    near = np.abs(densities - 0.5) < 0.03
    lines += ["## Where is the difference? (accuracy by initial density)", "", "![by density](accuracy_by_density.png)", ""]
    lines += [f"- {label}: mean accuracy for densities within 0.03 of 1/2: {by_density[i][near].mean():.3f}" for i, label in enumerate(rules)]

    lines += ["", "## Does the strategy scale to longer lattices? (1000 unbiased configurations, 2N steps)", ""]
    lines += ["| rule | " + " | ".join(f"N = {n}" for n in (149, 599, 999)) + " |", "|---|---|---|---|"]
    scaling = {label: [] for label in rules}
    for n in (149, 599, 999):
        bigger = DensityClassification(n_cells=n)
        batch = bigger.sample_unbiased(1000, np.random.default_rng(n))
        accuracy = bigger.evaluate(np.stack(list(rules.values())), batch).accuracy
        for label, value in zip(rules, accuracy, strict=True):
            scaling[label].append(value)
    lines += [f"| {label} | " + " | ".join(f"{v:.3f}" for v in values) + " |" for label, values in scaling.items()]

    rng = np.random.default_rng(8)
    initials = []
    while len(initials) < 2:
        state = (rng.random(task.n_cells) < 0.5).astype(np.uint8)
        if abs(int(state.sum()) - task.n_cells // 2) <= 3:
            initials.append(state)
    fig, axes = plt.subplots(len(initials), len(rules), figsize=(3.6 * len(rules), 4 * len(initials)), squeeze=False)
    for row, initial in enumerate(initials):
        answer = int(initial.sum() * 2 > task.n_cells)
        for col, (label, rule) in enumerate(rules.items()):
            history = space_time(rule, initial, task.n_steps, task.radius)
            final = history[-1]
            verdict = "correct" if (final == answer).all() else "WRONG"
            axes[row, col].imshow(history, cmap="Greys", aspect="auto", interpolation="nearest")
            axes[row, col].set_title(f"{label}\n{verdict}", fontsize=8)
            axes[row, col].set_xticks([])
            axes[row, col].set_ylabel(f"density {initial.mean():.3f}\ntime" if col == 0 else "")
    fig.tight_layout()
    fig.savefig(args.out / "space_time_comparison.png", dpi=150)
    plt.close(fig)
    lines += ["", "## Space-time diagrams on the same hard configurations", "", "![space-time](space_time_comparison.png)"]

    (args.out / "explain.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
