"""
Runs the comparison experiment: every algorithm, several independent runs (seeds).

For a given seed, all the algorithms share the initial population and the validation set
(a paired design), and all the runs share one big test set. Each run:
1. evolves rules on fresh uniform-density training batches until the evaluation budget is spent;
2. picks its champion: the final-population rule with the best validation accuracy;
3. evaluates the champion on the common test set (unbiased random configurations).

Usage::

    python -m ca_evolution.experiment --runs 30 --budget 20000 --out results/main
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ca_evolution.algorithms import METHODS, TrainingEnvironment
from ca_evolution.refine import Refiner
from ca_evolution.rules import to_hex
from ca_evolution.task import Batch, DensityClassification

TEST_SEED = 2026
VALIDATION_SEED = 1
TRAINING_SEED = 7
REFINE_SEED = 11


def test_set(task: DensityClassification, size: int) -> Batch:
    return task.sample_unbiased(size, np.random.default_rng(TEST_SEED))


def validation_set(task: DensityClassification, size: int, seed: int) -> Batch:
    return task.sample_unbiased(size, np.random.default_rng([VALIDATION_SEED, seed]))


def run_one(
    method: str,
    seed: int,
    task: DensityClassification,
    args: argparse.Namespace,
    test: Batch,
    out_dir: Path,
) -> dict:
    algorithm = METHODS[method].build(args.population)
    environment = TrainingEnvironment(
        task=task,
        batch_size=args.batch_size,
        budget=args.budget,
        rng=np.random.default_rng([TRAINING_SEED, seed]),
        schedule=METHODS[method].new_schedule(),
        log_every=args.log_every,
    )
    start = time.perf_counter()
    result = algorithm.run(environment)
    elapsed = time.perf_counter() - start

    validation = task.evaluate(result.final_population, validation_set(task, args.validation_size, seed))
    champion_index = int(np.argmax(validation.accuracy))
    champion = result.final_population[champion_index]
    stage1_hex = to_hex(champion)
    stage1_test_accuracy = float(task.evaluate(champion, test).accuracy[0])

    refinement: dict | None = None
    if METHODS[method].refine_generations:
        refine_start = time.perf_counter()
        champion, refined_validation, checkpoints = Refiner(task).refine(
            champion, METHODS[method].refine_generations, np.random.default_rng([REFINE_SEED, seed]), verbose=False
        )
        refinement = {
            "generations": METHODS[method].refine_generations,
            "time_seconds": time.perf_counter() - refine_start,
            "validation_accuracy": refined_validation,
            "checkpoints": checkpoints,
        }
    test_evaluation = task.evaluate(champion, test)

    summary = {
        "method": method,
        "algorithm": result.algorithm,
        "schedule": METHODS[method].schedule,
        "seed": seed,
        "config": {k: v for k, v in vars(args).items() if k not in ("methods", "out")},
        "time_seconds": elapsed,
        "evaluations_used": environment.used,
        "generations": len(result.history),
        "champion_hex": to_hex(champion),
        "champion_validation_accuracy": float(validation.accuracy[champion_index]),
        "champion_test_accuracy": float(test_evaluation.accuracy[0]),
        "champion_test_class_accuracies": test_evaluation.class_accuracies[0].tolist(),
        "stage1_champion_hex": stage1_hex,
        "stage1_test_accuracy": stage1_test_accuracy,
        "refinement": refinement,
        "history": [asdict(record) for record in result.history],
    }

    stem = out_dir / method / f"seed_{seed:03d}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(
        stem.with_suffix(".npz"),
        final_population=result.final_population,
        validation_errors=validation.errors,
        test_correct=np.packbits(test_evaluation.correct[0]),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--runs", type=int, default=30, help="independent runs (seeds) per method")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=20000, help="rule evaluations per run")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=0, help="print progress every this many generations (0 = silent)")
    parser.add_argument("--batch-size", type=int, default=100, help="training configurations per generation")
    parser.add_argument("--validation-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=10000)
    parser.add_argument("--n-cells", type=int, default=149)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/main"))
    args = parser.parse_args()

    task = DensityClassification(n_cells=args.n_cells, radius=args.radius)
    test = test_set(task, args.test_size)
    args.out.mkdir(parents=True, exist_ok=True)

    for seed in range(args.first_seed, args.first_seed + args.runs):
        for method in args.methods:
            if (args.out / method / f"seed_{seed:03d}.json").exists():
                continue
            summary = run_one(method, seed, task, args, test, args.out)
            refined = (
                f"  [stage 1: {summary['stage1_test_accuracy']:.4f}, refinement {summary['refinement']['time_seconds']:.0f}s]"
                if summary["refinement"]
                else ""
            )
            print(
                f"seed {seed:3d}  {summary['algorithm']:22s}  test acc {summary['champion_test_accuracy']:.4f}"
                f"  ({summary['time_seconds']:.1f}s, {summary['generations']} generations){refined}",
                flush=True,
            )


if __name__ == "__main__":
    main()
