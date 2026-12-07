"""
Stage 2: refining an evolved rule with a noise-aware (1 + lambda) evolutionary algorithm.

Evolution from scratch with small training batches finds the right *strategy*, but its fitness
estimates (100 configurations => +-5%) are far too noisy to fine-tune a rule by the last few
percent. Here, every generation:

1. ``lambda`` mutants (1-2 flipped bits) and the parent are evaluated on a fresh batch of hard
   (unbiased) configurations;
2. the best mutant, if it is at least as good as the parent, must be strictly better on a second,
   independent and larger batch (otherwise "the winner's curse" makes the rule drift downward);
3. every ``checkpoint_every`` generations the parent is measured on a fixed large validation set,
   the best rule seen so far is kept, and the search returns to it if the current rule has
   drifted clearly below it.

Usage::

    python -m ca_evolution.refine results/pilot --top 3 --generations 2000 --out results/refined
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ca_evolution.rules import from_hex, to_hex
from ca_evolution.task import DensityClassification

REFINE_VALIDATION_SEED = 31


@dataclass(frozen=True)
class Refiner:
    task: DensityClassification
    n_mutants: int = 32
    screening_size: int = 500
    confirmation_size: int = 2000
    validation_size: int = 5000
    checkpoint_every: int = 50
    revert_margin: float = 0.01
    """Return to the best rule when the current one is this much worse on the validation set."""

    def refine(
        self,
        rule: NDArray[np.uint8],
        generations: int,
        rng: np.random.Generator,
        log_prefix: str = "",
        verbose: bool = True,
    ) -> tuple[NDArray[np.uint8], float, list[dict]]:
        """:return: The best rule found (by validation), its validation accuracy and the checkpoints."""
        validation = self.task.sample_unbiased(self.validation_size, np.random.default_rng(REFINE_VALIDATION_SEED))
        parent = rule.copy()
        best_rule = parent.copy()
        best_accuracy = float(self.task.evaluate(parent, validation).accuracy[0])
        checkpoints = [{"generation": 0, "validation_accuracy": best_accuracy, "accepted": 0}]
        accepted = 0
        start = time.perf_counter()

        for generation in range(1, generations + 1):
            mutants = np.repeat(parent[None], self.n_mutants, axis=0)
            for mutant in mutants:
                mutant[rng.choice(mutant.shape[0], int(rng.integers(1, 3)), replace=False)] ^= 1
            screening = self.task.sample_unbiased(self.screening_size, rng)
            accuracy = self.task.evaluate(np.vstack([parent[None], mutants]), screening).accuracy
            challenger = int(np.argmax(accuracy[1:]))
            if accuracy[challenger + 1] >= accuracy[0]:
                confirmation = self.task.sample_unbiased(self.confirmation_size, rng)
                parent_accuracy, challenger_accuracy = self.task.evaluate(
                    np.vstack([parent[None], mutants[challenger][None]]), confirmation
                ).accuracy
                if challenger_accuracy > parent_accuracy:
                    parent = mutants[challenger]
                    accepted += 1

            if generation % self.checkpoint_every == 0:
                current = float(self.task.evaluate(parent, validation).accuracy[0])
                if current > best_accuracy:
                    best_accuracy, best_rule = current, parent.copy()
                elif current < best_accuracy - self.revert_margin:
                    parent = best_rule.copy()  # drifted down through noise: go back to the best rule
                checkpoints.append({"generation": generation, "validation_accuracy": current, "accepted": accepted})
                if verbose:
                    print(
                        f"{log_prefix}gen {generation:5d}  current {current:.4f}  best {best_accuracy:.4f}"
                        f"  accepted {accepted}  ({time.perf_counter() - start:.0f}s)",
                        flush=True,
                    )
        return best_rule, best_accuracy, checkpoints


@dataclass(frozen=True)
class PopulationRefiner:
    """
    Population-based refinement: a small elitist GA started from several good rules at once
    (possibly found by different methods), so that crossover can combine their parts.

    Every generation the whole population, *including the elite*, is evaluated on a fresh batch
    of hard configurations; re-evaluating the elite prevents a rule from keeping a lucky score.
    The best rule of every checkpoint is measured on a fixed validation set and the best one is kept.
    """

    task: DensityClassification
    population_size: int = 24
    elite_size: int = 6
    batch_size: int = 1500
    n_flips_max: int = 2
    validation_size: int = 5000
    checkpoint_every: int = 25

    def refine(
        self, start: list[NDArray[np.uint8]], generations: int, rng: np.random.Generator, verbose: bool = True
    ) -> tuple[NDArray[np.uint8], float, list[dict]]:
        from ca_evolution.algorithms.common import one_point_crossover

        validation = self.task.sample_unbiased(self.validation_size, np.random.default_rng(REFINE_VALIDATION_SEED))
        population = [rule.copy() for rule in start[: self.population_size]]
        while len(population) < self.population_size:
            mutant = start[len(population) % len(start)].copy()
            mutant[rng.choice(mutant.shape[0], int(rng.integers(1, self.n_flips_max + 1)), replace=False)] ^= 1
            population.append(mutant)
        population_array = np.stack(population)

        start_accuracy = self.task.evaluate(np.stack(start), validation).accuracy
        best_index = int(np.argmax(start_accuracy))
        best_rule, best_accuracy = start[best_index].copy(), float(start_accuracy[best_index])
        checkpoints = [{"generation": 0, "validation_accuracy": best_accuracy}]
        begin = time.perf_counter()

        for generation in range(1, generations + 1):
            batch = self.task.sample_unbiased(self.batch_size, rng)
            fitness = self.task.evaluate(population_array, batch).accuracy
            order = np.argsort(-fitness, kind="stable")
            elite = population_array[order[: self.elite_size]]

            if generation % self.checkpoint_every == 0:
                current = float(self.task.evaluate(elite[0], validation).accuracy[0])
                if current > best_accuracy:
                    best_accuracy, best_rule = current, elite[0].copy()
                checkpoints.append({"generation": generation, "validation_accuracy": current})
                if verbose:
                    print(
                        f"gen {generation:5d}  leader {current:.4f}  best {best_accuracy:.4f}"
                        f"  ({time.perf_counter() - begin:.0f}s)",
                        flush=True,
                    )

            children = []
            while len(children) < self.population_size - self.elite_size:
                a, b = rng.integers(0, self.elite_size, size=2)
                child = one_point_crossover(elite[a], elite[b], rng)[int(rng.integers(0, 2))] if a != b else elite[a].copy()
                child[rng.choice(child.shape[0], int(rng.integers(1, self.n_flips_max + 1)), replace=False)] ^= 1
                children.append(child)
            population_array = np.vstack([elite, np.stack(children)])

        return best_rule, best_accuracy, checkpoints


def load_champions(directories: list[Path]) -> list[tuple[float, float, str, str]]:
    """Stage-1 champions as (validation accuracy, test accuracy, hex, origin), best validation first."""
    champions = []
    for directory in directories:
        for path in directory.glob("*/seed_*.json"):
            s = json.loads(path.read_text())
            champions.append(
                (s["champion_validation_accuracy"], s["champion_test_accuracy"], s["champion_hex"], f"{s['algorithm']} seed {s['seed']}")
            )
        for path in directory.glob("refined_*.json"):  # already refined rules can be refined further
            s = json.loads(path.read_text())
            champions.append(
                (s["refined_validation_accuracy"], s["refined_test_accuracy"], s["refined_hex"], f"{s['origin']} + refine")
            )
    champions.sort(reverse=True)
    return champions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+", help="experiment directories with champions to refine")
    parser.add_argument("--top", type=int, default=3, help="use this many best champions (chosen by validation accuracy)")
    parser.add_argument("--mode", choices=["single", "population"], default="single",
                        help="single: (1+lambda) on each champion separately; population: one GA started from all of them")
    parser.add_argument("--generations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/refined"))
    args = parser.parse_args()
    from ca_evolution.experiment import test_set

    champions = load_champions(args.results)[: args.top]
    task = DensityClassification()
    test = test_set(task, 10000)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mode == "population":
        for _, test_accuracy, _, origin in champions:
            print(f"start: {origin} (test {test_accuracy:.4f})", flush=True)
        rule, validation_accuracy, checkpoints = PopulationRefiner(task).refine(
            [from_hex(c[2]) for c in champions], args.generations, np.random.default_rng(args.seed)
        )
        test_accuracy = float(task.evaluate(rule, test).accuracy[0])
        print(f"=== population refinement: test accuracy {test_accuracy:.4f}  rule {to_hex(rule)}", flush=True)
        (args.out / "refined_population.json").write_text(
            json.dumps(
                {
                    "origin": f"population refinement [{args.out.name}]",
                    "start_origins": [c[3] for c in champions],
                    "start_hexes": [c[2] for c in champions],
                    "start_test_accuracy": max(c[1] for c in champions),
                    "refined_hex": to_hex(rule),
                    "refined_validation_accuracy": validation_accuracy,
                    "refined_test_accuracy": test_accuracy,
                    "checkpoints": checkpoints,
                },
                indent=1,
            )
        )
        return

    refiner = Refiner(task)
    for index, (_, start_accuracy, rule_hex, origin) in enumerate(champions):
        print(f"=== {origin}: start test accuracy {start_accuracy:.4f}", flush=True)
        rule, validation_accuracy, checkpoints = refiner.refine(
            from_hex(rule_hex), args.generations, np.random.default_rng([args.seed, index]), log_prefix=f"[{index}] "
        )
        test_accuracy = float(task.evaluate(rule, test).accuracy[0])
        print(f"=== {origin}: refined test accuracy {test_accuracy:.4f}  rule {to_hex(rule)}", flush=True)
        (args.out / f"refined_{index}.json").write_text(
            json.dumps(
                {
                    "origin": origin,
                    "start_hex": rule_hex,
                    "start_test_accuracy": start_accuracy,
                    "refined_hex": to_hex(rule),
                    "refined_validation_accuracy": validation_accuracy,
                    "refined_test_accuracy": test_accuracy,
                    "checkpoints": checkpoints,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
