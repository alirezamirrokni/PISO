from dataclasses import asdict, dataclass
from itertools import product

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
import numba as nb
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..common import STYLES, RunStore, legend_below, save_figure, short_hash, style_axis
from .methods import CROSS, METHODS, SMOOTH, TRACK, TRACKER, evaluate
from .problem import gradients, make_problem


@dataclass(frozen=True)
class Case:
    dimension: int
    smoothness: float
    noise: float
    radius: float
    budget: int


def checkpoints(budget, count):
    # Integer deployments at which the most recent completed iterate is read.
    count = min(count, budget)
    return np.arange(1, count + 1) * budget // count


def make_cases(config):
    exp, suites = config["experiment"], config["suites"]
    base = {"dimension": exp["dimension"], "smoothness": exp["hidden_smoothness"],
            "noise": exp["noise"], "radius": exp["radius"]}

    def case(budget=None, **overrides):
        values = {**base, **overrides}
        return Case(**values, budget=budget if budget is not None else values["dimension"] * exp["deployments_per_dimension"])

    result = []
    if "smoothness" in suites:
        suite = suites["smoothness"]
        result += [("smoothness", case(smoothness=value, noise=noise), method)
                   for value, noise, method in product(suite["values"], suite["noise_levels"], suite["methods"])]
    if "dimension" in suites:
        suite = suites["dimension"]
        result += [("dimension", case(dimension=value), method) for value, method in product(suite["values"], suite["methods"])]
    if "radius" in suites:
        suite = suites["radius"]
        result += [("radius", case(radius=value, noise=suite["noise"]), method)
                   for value, method in product(suite["values"], suite["methods"])]
    if "warm_start" in suites:
        suite = suites["warm_start"]
        result += [("warm_start", case(budget=budget, smoothness=value), method)
                   for value, budget, method in product(suite["smoothness_values"], suite["budgets"], suite["methods"])]
    return result


def grid(exp, case, method):
    steps = 2.0 ** -np.asarray(exp["step_exponents"], dtype=float)
    if METHODS[method][0] in (TRACK, TRACKER, SMOOTH, CROSS):
        values = 2.0 ** -np.asarray(exp["gain_exponents"], dtype=float) / case.dimension
    elif method == "ZOSMany":
        values = np.rint(case.dimension * np.array(exp["dimension_multipliers"], dtype=float))
    else:
        values = np.array(exp["direction_counts"], dtype=float)
    return steps, values


def evaluate_grid(exp, case, method, steps, parameters, seed, count, budgets):
    if (case.dimension < 2 or not 0 <= case.smoothness < 1 or case.radius <= 0 or case.noise < 0
            or case.budget < 1 or count < 1 or budgets[0] < 1):
        raise ValueError(f"Invalid controlled problem: {case}")
    scores, used = evaluate(*METHODS[method], case.dimension, case.smoothness, case.noise,
                            case.radius, exp["warm_radius"], steps, parameters, seed, count,
                            exp["oracle_seed_offset"], budgets)
    if not np.isfinite(scores).all() or np.any(used < 0) or np.any(used > budgets):
        raise RuntimeError(f"Invalid scores or deployment accounting for {method} on {case}")
    return scores, used


def tune_and_evaluate(exp, case, method):
    steps, parameters = grid(exp, case, method)
    scores, _ = evaluate_grid(exp, case, method, steps, parameters, exp["tuning_seed"],
                              exp["tuning_problems"], np.array([case.budget]))
    means = scores[:, :, :, 0].mean(axis=2)
    step, parameter = np.unravel_index(means.argmin(), means.shape)
    budgets = checkpoints(case.budget, exp["checkpoints"])
    values, used = evaluate_grid(exp, case, method, steps[step:step+1], parameters[parameter:parameter+1],
                                 exp["evaluation_seed"], exp["evaluation_problems"], budgets)
    return {"steps": steps, "parameters": parameters, "tuning_scores": means, "choice": (step, parameter),
            "deployments": budgets, "scores": values[0, 0], "used": used[0, 0]}


def mean_and_se(values):
    count = values.shape[0]
    error = values.std(axis=0, ddof=1) / np.sqrt(count) if count > 1 else np.zeros(values.shape[1:])
    return values.mean(axis=0), error


def study_rows(suite, case, method, result, tuning_count):
    mean, se = mean_and_se(result["scores"])
    step, parameter = result["choice"]
    metadata = dict(suite=suite, **asdict(case), method=method, step=result["steps"][step],
                    parameter=result["parameters"][parameter], n=result["scores"].shape[0])
    rows = [dict(metadata, deployments=budget, mean=value, se=error, deployments_used=used)
            for budget, value, error, used in zip(result["deployments"], mean, se, result["used"].max(axis=0))]
    tuning = [dict(metadata, n=tuning_count, step=step_value, parameter=parameter_value, tuning_mean=result["tuning_scores"][i, j],
                   selected=(i, j) == (step, parameter))
              for i, step_value in enumerate(result["steps"]) for j, parameter_value in enumerate(result["parameters"])]
    return rows, tuning


def guided_study(exp, spec, case):
    budgets = np.array(sorted(set(spec["budgets"])), dtype=np.int64)
    steps = 2.0 ** -np.asarray(spec["step_exponents"], dtype=float)
    weights = np.array(spec["isotropic_weights"], dtype=float)
    tuning_count = spec.get("tuning_problems", exp["tuning_problems"])
    evaluation_count = spec.get("evaluation_problems", exp["evaluation_problems"])
    scores, _ = evaluate_grid(exp, case, "GuidedZO", steps, weights, exp["tuning_seed"], tuning_count, budgets)
    scores = scores.mean(axis=2)
    best_steps = scores.argmin(axis=0)
    best_weights = scores.min(axis=0).argmin(axis=0)
    rows = []
    # Only replay steps selected on the tuning problems for at least one budget.
    for j, weight in enumerate(weights):
        for i in np.unique(best_steps[j]):
            values, used = evaluate_grid(exp, case, "GuidedZO", steps[i:i+1], weights[j:j+1],
                                         exp["evaluation_seed"], evaluation_count, budgets)
            mean, se = mean_and_se(values[0, 0])
            for k in np.flatnonzero(best_steps[j] == i):
                rows.append(dict(**asdict(case), deployments=budgets[k], omega=round(1 - weight, 12),
                                 step=steps[i], tuning_mean=scores[i, j, k], selected=j == best_weights[k],
                                 mean=mean[k], se=se[k], n=evaluation_count, deployments_used=used[0, 0, :, k].max()))
    return rows


def starting_alignment(case, seed, count):
    known, hidden, x = [np.zeros(case.dimension) for _ in range(3)]
    values = []
    for offset in range(count):
        gradients(x, make_problem(case.dimension, seed + offset, case.smoothness), known, hidden)
        total = known + hidden
        values.append(float((known @ total) ** 2 / ((known @ known) * (total @ total))))
    return float(np.mean(values))


def run(config, output_dir, jobs=1):
    nb.set_num_threads(min(max(1, jobs), nb.config.NUMBA_NUM_THREADS))
    exp = config["experiment"]
    train, test = exp["tuning_seed"], exp["evaluation_seed"]
    largest_tuning = max([exp["tuning_problems"], *(spec.get("tuning_problems", 0) for spec in config["suites"].values())])
    if exp["warm_radius"] <= 0 or exp["checkpoints"] < 1 or train + largest_tuning > test:
        raise ValueError("The warm radius and checkpoint count must be positive and tuning seeds must precede evaluation seeds")
    store = RunStore(output_dir / "runs")
    trajectories, choices = [], []
    for suite, case, method in tqdm(make_cases(config), desc="controlled"):
        key = short_hash([exp, asdict(case), method])
        result = store.load(key)
        if result is None:
            result = tune_and_evaluate(exp, case, method)
            store.save(key, result)
        rows, tuning = study_rows(suite, case, method, result, exp["tuning_problems"])
        trajectories.extend(rows)
        choices.extend(tuning)
    if trajectories:
        data = pd.DataFrame(trajectories)
        data.to_csv(output_dir / "trajectories.csv", index=False)
        data[data.deployments == data.budget].to_csv(output_dir / "summary.csv", index=False)
        pd.DataFrame(choices).to_csv(output_dir / "tuning.csv", index=False)
        if "smoothness" in config["suites"]:
            plot(data, config["plotting"], output_dir / "controlled")

    guided, alignment = [], []
    for name in ("guided_early", "guided"):
        if name not in config["suites"]:
            continue
        spec = config["suites"][name]
        for value in tqdm(spec["smoothness_values"], desc=name):
            case = Case(exp["dimension"], value, exp["noise"], exp["radius"], max(spec["budgets"]))
            key = short_hash([name, exp, spec, asdict(case)])
            rows = store.load(key)
            if rows is None:
                rows = guided_study(exp, spec, case)
                store.save(key, rows)
            guided.extend(dict(row, suite=name) for row in rows)
            count = spec.get("evaluation_problems", exp["evaluation_problems"])
            alignment.append(dict(suite=name, dimension=case.dimension, smoothness=value, n=count,
                                  mean_squared_cosine=starting_alignment(case, exp["evaluation_seed"], count)))
    if guided:
        pd.DataFrame(guided).sort_values(["suite", "smoothness", "deployments", "omega"]).to_csv(output_dir / "guided.csv", index=False)
        pd.DataFrame(alignment).to_csv(output_dir / "guided_alignment.csv", index=False)


PLOT_LABELS = {"PISOWarm": "PISO (warm start)", "PISO": r"PISO ($m_0=0$)",
               "TrackerWarm": r"Tracker ($\gamma=0$)", "ZOS": "ZOS (tuned directions)",
               "ZOSMany": r"ZOS ($\geq d$ directions)", "PZOS": r"Memoryless ($m_t=0$)"}
PLOT_STYLES = {"PISOWarm": STYLES["GaussianPISO"], "PISO": {**STYLES["GaussianPISO"], "linestyle": ":", "markerfacecolor": "white"},
               "TrackerWarm": {**STYLES["ZO_OGVR"], "linestyle": "--"}, "ZOS": STYLES["ZOS"],
               "ZOSMany": {**STYLES["ZO_TG"], "linestyle": "--"}, "PZOS": STYLES["PZOS"]}


def plot(data, settings, stem):
    frame = data[(data.suite == "smoothness") & (data.noise == settings["noise"])]
    endpoints = frame[frame.deployments == frame.budget]
    progress = frame[frame.smoothness == settings["hidden_smoothness"]]
    figure, axes = plt.subplots(1, 2, figsize=(3.4, 2.35))
    for axis, panel, column, xlabel in zip(axes, (endpoints, progress), ("smoothness", "deployments"),
                                           (r"$L_v$", r"Deployments ($10^3$)")):
        for method in settings["methods"]:
            values = panel[panel.method == method].sort_values(column)
            if values.empty:
                continue
            x = values[column] / (1000 if column == "deployments" else 1)
            style = PLOT_STYLES[method]
            axis.fill_between(x, np.maximum(values["mean"] - values.se, 1e-12), values["mean"] + values.se,
                              color=style["color"], alpha=0.18, linewidth=0)
            axis.semilogy(x, values["mean"], label=PLOT_LABELS[method], lw=1.25, markersize=3.0,
                          markevery=max(1, len(values) // 6), **style)
        axis.set_xlabel(xlabel)
        axis.grid(True, alpha=0.30)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
        axis.yaxis.set_minor_formatter(NullFormatter())
        style_axis(axis, label_size=8, tick_size=7, title_size=8)
    axes[0].set_ylabel(r"$\|\nabla F\|^2$")
    legend_below(figure, *axes[0].get_legend_handles_labels(), size=7.2, y=0.015, columns=2)
    figure.tight_layout(rect=(0, 0.24, 1, 1), w_pad=0.8, pad=0.6)
    save_figure(figure, stem)
