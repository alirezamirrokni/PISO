from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..common import RunStore, hash_seed, short_hash
from ..classification.problem import StrategicClassification, load_dataset
from .problem import PricingProblem


def _initialize(config):
    global settings, problems
    settings = config
    problems = {}
    if "taus" in config["experiment"]:
        spec = config["problem"]
        dataset = load_dataset(spec)
        problems = {tau: StrategicClassification(dataset, tau, spec) for tau in config["experiment"]["taus"]}


def _pair(task):
    panel, replicate, name = task
    exp, spec, p = settings["experiment"], settings["problem"], settings["methods"][name]
    seed = f"{exp['seed']}:{panel}:{replicate}"
    if problems:
        from ..classification.methods import piso
        problem = problems[panel]
    else:
        from .methods import piso
        instance_rng = np.random.RandomState(hash_seed(f"instance:{seed}"))
        rho = instance_rng.uniform(spec["rho_low"], spec["rho_high"], spec["products"])
        problem = PricingProblem(panel, rho, spec)
    # A separate stream for initialization keeps the update probes paired.
    rows = []
    for warm in (False, True):
        rng = np.random.RandomState(hash_seed(f"updates:{seed}"))
        warm_rng = np.random.RandomState(hash_seed(f"warm:{seed}")) if warm else None
        trace = piso(problem, p, rng, exp["max_samples"], exp.get("metric_samples", 0),
                     cycle="cycle_length" in p, mixing=p.get("lambda"), warm_rng=warm_rng, strict_budget=True)
        row = dict(panel=panel, run=replicate, method=name, warm=warm, samples=trace.samples[-1],
                   updates=len(trace.samples) - 1, objective=trace.objectives[-1],
                   initialization=(2 * problem.n + 1) * p["batch_initial"] if warm else 0)
        if problems:
            metrics = problem.metrics(trace.final_x)
            row.update(test_loss=metrics["test_loss"], test_accuracy=metrics["test_accuracy"])
        rows.append(row)
    return rows


def run_comparison(config, output_dir, jobs):
    exp = config["experiment"]
    panels = exp.get("weeks", exp.get("taus"))
    methods = [name for name in config["methods"] if name.endswith(("PISO", "PISO2"))]
    tasks = list(product(panels, range(1, exp["simulations"] + 1), methods))
    store = RunStore(output_dir / "runs")
    keys = [short_hash([config, task]) for task in tasks]
    pending = [(task, key) for task, key in zip(tasks, keys) if store.load(key) is None]
    with ProcessPoolExecutor(max_workers=jobs, initializer=_initialize, initargs=(config,)) as pool:
        results = pool.map(_pair, [task for task, _ in pending], chunksize=4)
        for (_, key), result in zip(pending, tqdm(results, total=len(pending), desc="warm start")):
            store.save(key, result)
    data = pd.DataFrame([row for key in keys for row in store.load(key)])
    data.to_csv(output_dir / "endpoints.csv", index=False)
    scores = ["objective"] + (["test_loss", "test_accuracy"] if "taus" in exp else [])
    summary = data.groupby(["method", "panel", "warm"])[["samples", "updates", "initialization", *scores]].mean()
    summary.to_csv(output_dir / "summary.csv")
    paired = data.pivot(index=["method", "panel", "run"], columns="warm", values=scores)
    changes = paired.xs(True, axis=1, level="warm") - paired.xs(False, axis=1, level="warm")
    changes.groupby(["method", "panel"]).agg(["mean", "sem"]).to_csv(output_dir / "paired_changes.csv")
