from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sparsrot-matplotlib"))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


EPS = 1e-300
METHOD_COLORS = {
    "Rand-SROT": "#4c78a8",
    "Nys-SROT": "#b5bd00",
    "Trunc-SROT": "#17becf",
    "PosFeat-SROT": "#8e44ad",
    "SparSink-OT": "#cd670e",
    "Boundary-SROT": "#8c564b",
    "SparSROT": "#d62728",
}
METHOD_LABELS = {
    "Rand-SROT": "Rand-SROT",
    "Nys-SROT": "Nys-SROT",
    "Trunc-SROT": "Trunc-SROT",
    "PosFeat-SROT": "PosFeat-SROT",
    "SparSink-OT": "SparSink-OT",
    "Boundary-SROT": "Boundary-SROT",
    "SparSROT": "SparSROT",
}

METHOD_GROUPS = {
    "all": ["Rand-SROT", "Nys-SROT", "Trunc-SROT", "PosFeat-SROT", "SparSink-OT", "Boundary-SROT", "SparSROT"],
    "rand_nys_sparsrot": ["Rand-SROT", "Nys-SROT", "SparSROT"],
    "trunc_posfeat_sparsrot": ["Trunc-SROT", "PosFeat-SROT", "SparSROT"],
    "boundary_sparsink_sparsrot": ["Boundary-SROT", "SparSink-OT", "SparSROT"],
}
DIMENSION_STYLES = {
    5: ("o", "-"),
    10: ("v", "--"),
    20: ("x", "-."),
    50: ("s", ":"),
}

METHOD_LABELS = {
    "Rand-SROT": "Rand-SROT",
    "Nys-SROT": "Nys-SROT",
    "Trunc-SROT": "Trunc-SROT",
    "PosFeat-SROT": "PosFeat-SROT",
    "SparSink-OT": "SparSink-OT",
    "Boundary-SROT": "Boundary-SROT",
    "SparSROT": "SparSROT",
}

def parse_csv(text: str, convert):
    return [convert(item.strip()) for item in text.split(",") if item.strip()]

def finite_mean(values: pd.Series) -> float:
    array = np.asarray(values, float)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def finite_se(values: pd.Series) -> float:
    array = np.asarray(values, float)
    array = array[np.isfinite(array)]
    return float(array.std(ddof=1) / np.sqrt(array.size)) if array.size > 1 else 0.0


def summarize(raw: pd.DataFrame, lambda_value: float | None, x_axis: str) -> pd.DataFrame:
    required = {
        "case", "d", "epsilon", "method", "target_s",
        "actual_nnz", "budget_multiplier", "rep", "rmae",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"raw CSV is missing columns: {missing}")
    if x_axis == "actual_nnz" and "actual_nnz" not in raw.columns:
        raise ValueError("--x-axis actual_nnz requires the actual_nnz column")

    data = raw.copy()
    if lambda_value is not None:
        if "lambda" not in data.columns:
            raise ValueError("--lambda requires raw results with a lambda column")
        data = data[np.isclose(data["lambda"], lambda_value)]
    if data.empty:
        raise ValueError("no rows remain after the lambda filter")
    if not np.isfinite(data["rmae"]).all():
        raise ValueError("rmae contains NaN or inf; inspect the raw experiment output first")

    keys = ["case", "d", "epsilon", "method", "target_s"]
    if "lambda" in data.columns:
        keys.insert(3, "lambda")
    summary = (
        data.groupby(keys, as_index=False)
        .agg(
            rmae_mean=("rmae", finite_mean),
            rmae_se=("rmae", finite_se),
            actual_nnz_mean=("actual_nnz", "mean"),
            budget_multiplier=("budget_multiplier", "first"),
            reps=("rep", "nunique"),
        )
        .sort_values(keys)
    )
    summary["x_value"] = summary["actual_nnz_mean"] if x_axis == "actual_nnz" else summary["target_s"]
    summary["log10_rmae"] = np.log10(np.maximum(summary["rmae_mean"], EPS))
    lower = np.maximum(summary["rmae_mean"] - summary["rmae_se"], EPS)
    upper = np.maximum(summary["rmae_mean"] + summary["rmae_se"], EPS)
    summary["log10_err_lower"] = np.maximum(summary["log10_rmae"] - np.log10(lower), 0.0)
    summary["log10_err_upper"] = np.maximum(np.log10(upper) - summary["log10_rmae"], 0.0)
    return summary


def ordered(values, preferred):
    present = list(dict.fromkeys(values))
    return [item for item in preferred if item in present] + [item for item in present if item not in preferred]


def dimension_style(dimension: int, position: int) -> tuple[str, str]:
    fallback = [("D", "-"), ("P", "--"), ("*", "-.")]
    return DIMENSION_STYLES.get(int(dimension), fallback[position % len(fallback)])


def plot_group(
    summary: pd.DataFrame,
    methods: list[str],
    cases: list[str],
    epsilons: list[float],
    dimensions: list[int],
    x_axis: str,
    out_base: Path,
) -> None:
    nrows, ncols = len(epsilons), len(cases)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.35 * ncols, 2.35 * nrows + 0.85),
        sharex=True,
        squeeze=False,
    )
    for row, epsilon in enumerate(epsilons):
        for col, case in enumerate(cases):
            ax = axes[row, col]
            panel = summary[(summary["case"] == case) & np.isclose(summary["epsilon"], epsilon)]
            for method in methods:
                for position, dimension in enumerate(dimensions):
                    curve = panel[(panel["method"] == method) & (panel["d"] == dimension)].sort_values("x_value")
                    if curve.empty:
                        continue
                    marker, linestyle = dimension_style(dimension, position)
                    yerr = np.vstack((curve["log10_err_lower"], curve["log10_err_upper"]))
                    ax.errorbar(
                        np.log10(curve["x_value"]), curve["log10_rmae"], yerr=yerr,
                        color=METHOD_COLORS.get(method, "#555555"), marker=marker, linestyle=linestyle,
                        linewidth=1.5, markersize=3.8, markeredgewidth=0.75,
                        capsize=1.8, elinewidth=0.75,
                    )
            ax.set_title(rf"{case}, $\epsilon={epsilon:g}$", fontsize=10.5, pad=5)
            ax.grid(alpha=0.22, linewidth=0.6)
            ax.tick_params(direction="out", length=3, width=0.75, labelsize=8.5)
            for spine in ax.spines.values():
                spine.set_linewidth(0.75)
            if col == 0:
                ax.set_ylabel(r"$\log_{10}(\mathrm{RMAE})$", fontsize=9.5)
            if row == nrows - 1:
                xlabel = r"$\log_{10}(\mathrm{actual\ nnz})$" if x_axis == "actual_nnz" else r"$\log_{10}(s)$"
                ax.set_xlabel(xlabel, fontsize=9.5)

    method_handles = [
        Line2D([0], [0], color=METHOD_COLORS.get(method, "#555555"), linewidth=2.0,
               label=METHOD_LABELS.get(method, method))
        for method in methods
    ]
    dimension_handles = [
        Line2D([0], [0], color="black", marker=dimension_style(dimension, position)[0],
               linestyle=dimension_style(dimension, position)[1], linewidth=1.25, markersize=4.0,
               label=rf"$d={dimension}$")
        for position, dimension in enumerate(dimensions)
    ]
    legend = fig.legend(
        handles=method_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=len(method_handles), frameon=False, fontsize=10, handlelength=2.35, columnspacing=1.35,
    )
    fig.add_artist(legend)
    fig.legend(
        handles=dimension_handles, loc="upper center", bbox_to_anchor=(0.5, 0.948),
        ncol=len(dimension_handles), frameon=False, fontsize=9.5, handlelength=2.15, columnspacing=1.35,
    )
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.085, top=0.845, wspace=0.23, hspace=0.30)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(f"{out_base}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RMAE.py raw results as manuscript-style panels.")
    parser.add_argument("--raw", type=Path, default=None, help="raw CSV; defaults to <results-dir>/sparsrot_rmse_raw_<tag>.csv")
    parser.add_argument("--results-dir", type=Path, default=Path("rmse_output"))
    parser.add_argument("--out-dir", type=Path, default=None, help="figure directory; defaults to <results-dir>/figures")
    parser.add_argument("--tag", type=str, default="main")
    parser.add_argument("--lambda", dest="lambda_value", type=float, default=math.nan,
                        help="set to NaN to retain all lambda values")
    parser.add_argument("--tau", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--x-axis", choices=["target_s", "actual_nnz"], default="target_s")
    parser.add_argument(
        "--groups",
        type=str,
        default="rand_nys_sparsrot,trunc_posfeat_sparsrot,boundary_sparsink_sparsrot",
        help="comma-separated: all, rand_nys_sparsrot, trunc_posfeat_sparsrot, boundary_sparsink_sparsrot",
    )
    args = parser.parse_args()
    raw_path = args.raw or args.results_dir / f"sparsrot_rmse_raw_{args.tag}.csv"
    out_dir = args.out_dir or args.results_dir / "figures"
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"cannot find RMAE raw results: {raw_path}; run RMAE.py first or pass --raw PATH"
        )
    if args.tau is not None:
        raise ValueError("--tau is no longer a plotting input; use --lambda instead")
    lambda_value = None if math.isnan(args.lambda_value) else args.lambda_value
    raw = pd.read_csv(raw_path)
    summary = summarize(raw, lambda_value=lambda_value, x_axis=args.x_axis)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"sparsrot_rmae_plot_summary_{args.tag}.csv"
    summary.to_csv(summary_path, index=False)

    requested_groups = parse_csv(args.groups, str)
    unknown_groups = [group for group in requested_groups if group not in METHOD_GROUPS]
    if unknown_groups:
        raise ValueError(f"unknown groups: {unknown_groups}")

    lambda_values = sorted(summary["lambda"].unique()) if "lambda" in summary.columns else [math.nan]
    for current_lambda in lambda_values:
        if "lambda" in summary.columns:
            lambda_summary = summary[np.isclose(summary["lambda"], current_lambda)]
            lambda_suffix = f"_lambda{current_lambda:g}" if len(lambda_values) > 1 else ""
        else:
            lambda_summary = summary
            lambda_suffix = ""
        cases = ordered(lambda_summary["case"], ["C1", "C2", "C3"])
        epsilons = sorted(lambda_summary["epsilon"].unique(), reverse=True)
        dimensions = ordered(lambda_summary["d"], [5, 10, 20, 50])
        for group in requested_groups:
            methods = [method for method in METHOD_GROUPS[group] if method in set(lambda_summary["method"])]
            if not methods:
                continue
            plot_group(
                lambda_summary, methods, cases, epsilons, dimensions, args.x_axis,
                out_dir / f"sparsrot_rmae_{group}_{args.tag}{lambda_suffix}",
            )
    print(f"summary={summary_path}")
    print(f"figures={out_dir}")


if __name__ == "__main__":
    main()
