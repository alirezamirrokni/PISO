import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ..common import STYLES, label, legend_below, save_figure, style_axis
from .experiment import normalize
from .methods import METHODS, PISO


def variant_methods(config):
    methods = {name: config["methods"][name] for name in config["plotting"]["normalization_methods"]}
    for name, params in config["methods"].items():
        if not issubclass(METHODS[name], PISO):
            continue
        methods[name] = params
        for suffix, warm, cross in (("warm", True, False), ("cross", False, True), ("warm_cross", True, True)):
            methods[f"{name}:{suffix}"] = dict(params, warm_start=warm, cross_evaluation=cross)
    return methods


def report_variants(raw, config, output_dir):
    references = config["plotting"]["normalization_methods"]
    raw = normalize(raw, references)
    raw.to_csv(output_dir / "runs.csv", index=False)
    runs = raw[~raw.method.isin(references)].copy()
    runs["base"] = runs.method.str.partition(":")[0]
    runs["variant"] = runs.method.str.partition(":")[2].replace("", "plain")
    iterations = config["experiment"]["iterations"]
    budget = 3 * iterations
    keys = ["base", "variant", "instance"]
    final = runs[runs.iteration == iterations].copy()
    # An unfinished warm start leaves the initial decision unchanged.
    matched = runs[(runs.oracle_calls <= budget) | (runs.iteration == 0)].groupby(keys, sort=False).tail(1)
    matched = matched.assign(oracle_calls=matched.oracle_calls.where(matched.oracle_calls <= budget, 0))
    results = final.set_index(keys)[["dimension", "oracle_calls", "normalized"]].rename(
        columns={"oracle_calls": "calls_at_final", "normalized": "at_final"})
    results = results.join(matched.set_index(keys)[["iteration", "oracle_calls", "normalized"]].rename(
        columns={"iteration": "matched_updates", "oracle_calls": "matched_calls", "normalized": "at_budget"}))
    results["extra_calls"] = results.calls_at_final - budget
    results.to_csv(output_dir / "endpoints.csv")
    summary = results.groupby(["base", "variant"]).agg(
        instances=("dimension", "size"), extra_calls=("extra_calls", "median"),
        updates_at_budget=("matched_updates", "median"), median_at_final=("at_final", "median"),
        median_at_budget=("at_budget", "median"))
    summary.to_csv(output_dir / "summary.csv")
    plot(results, iterations, budget, output_dir / f"{config['family']}_variants")


def plot(results, iterations, budget, stem):
    # Pair each warm run with its plain counterpart before aggregating.
    paired = results.set_index("dimension", append=True)[["at_final", "at_budget"]].unstack("variant")
    differences = paired.xs("warm", axis=1, level="variant") - paired.xs("plain", axis=1, level="variant")
    groups = (differences.index.get_level_values("dimension") - 1) // 50
    medians = differences.groupby(["base", groups]).median()
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "mathtext.default": "bf"}):
        figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.65))
        for axis, column, title in zip(axes, ("at_final", "at_budget"),
                                       (f"{iterations} updates", f"{budget:,} deployments")):
            axis.axhline(0, lw=0.9, color="0.35", linestyle="--")
            for base in results.index.get_level_values("base").unique():
                values = medians.loc[base, column]
                axis.plot(50 * values.index + 25, values, label=label(base), lw=1.5, markersize=4.5,
                          **STYLES[base])
            axis.set_title(title)
            axis.set_xlabel("Problem dimension")
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.set_xticks(50 * np.unique(groups) + 25)
            axis.set_xticklabels([f"{50 * i + 1}–{50 * (i + 1)}" for i in np.unique(groups)])
            axis.grid(alpha=0.28)
            style_axis(axis, 10, 8, 11)
        axes[0].set_ylabel("Warm − plain objective", fontsize=10)
        legend_below(figure, *axes[0].get_legend_handles_labels(), size=10, y=0.015)
        figure.tight_layout(rect=(0, 0.14, 1, 1), pad=0.6)
        save_figure(figure, stem)
