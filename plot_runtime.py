
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sparsrot-matplotlib"))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


METHOD_STYLE = {
    "Dense-SROT": ("#4d4d4d", "DenseSROT"),
    "Nys-SROT": ("#4fc3d4", "NysSROT"),
    "PosFeat-SROT": ("#4c78a8", "FeatSROT"),
    "Trunc-SROT": ("#9467bd", "TruncSROT"),
    "SparSROT": ("#d33a32", "SparSROT"),
    "Rand-SROT": ("#4c78a8", "Rand-SROT"),
    "Boundary-SROT": ("#8c564b", "Boundary-SROT"),
    "SparSink-OT": ("#cd670e", "SparSink-OT"),
}
EPS_STYLE = {
    0.1: ("o", "-"),
    0.01: ("v", "--"),
    0.001: ("D", ":"),
}
ALIASES = {
    "TopK-SROT": "Trunc-SROT",
    "Trunc-SparSROT": "Trunc-SROT",
}


def parse_csv(text: str, cast=str) -> list:
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def finite_se(values: pd.Series) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0


def aggregate(raw: pd.DataFrame, metric: str) -> pd.DataFrame:
    required = {"n", "epsilon", "method", metric}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"runtime CSV is missing columns: {sorted(missing)}")
    raw = raw.copy()
    raw["method"] = raw["method"].replace(ALIASES)
    keys = ["n", "epsilon", "method"]
    return raw.groupby(keys, as_index=False).agg(
        time_sec_mean=(metric, "mean"),
        time_sec_se=(metric, finite_se),
        reps=(metric, "count"),
    )


def eps_style(epsilon: float) -> tuple[str, str]:
    for reference, style in EPS_STYLE.items():
        if np.isclose(epsilon, reference, rtol=0.0, atol=1e-12):
            return style
    return "s", "-."


def eps_label(epsilon: float) -> str:
    return rf"$\epsilon = {epsilon:g}$"


def plot(summary: pd.DataFrame, methods: list[str], epsilons: list[float], metric: str, error_bars: bool):
    methods = [ALIASES.get(method, method) for method in methods]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 1.2,
    })
    fig, ax = plt.subplots(figsize=(7.25, 5.0), constrained_layout=False)
    present_methods = [method for method in methods if method in set(summary["method"])]
    present_epsilons = [epsilon for epsilon in epsilons if np.any(np.isclose(summary["epsilon"], epsilon))]

    for method in present_methods:
        color, _ = METHOD_STYLE.get(method, ("#333333", method))
        if method == "SparSROT":
            linewidth = 3.0
        else:
            linewidth = 2.4 if method == "Dense-SROT" else 1.8
        alpha = 1.0
        for epsilon in present_epsilons:
            data = summary[(summary["method"] == method) & np.isclose(summary["epsilon"], epsilon)]
            if data.empty:
                continue
            data = data.sort_values("n")
            marker, linestyle = eps_style(epsilon)
            x = np.log10(data["n"].to_numpy(float))
            y = data["time_sec_mean"].to_numpy(float)
            if error_bars:
                ax.errorbar(x, y, yerr=data["time_sec_se"].to_numpy(float), color=color,
                            marker=marker, linestyle=linestyle, linewidth=linewidth,
                            markersize=6.6, capsize=2.5, alpha=alpha)
            else:
                ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                        linewidth=linewidth, markersize=6.6, alpha=alpha)

    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}(n)$", fontsize=18)
    ax.set_ylabel("CPU time (s)" if metric == "cpu_sec" else "Wall time (s)", fontsize=18)
    ax.tick_params(axis="both", labelsize=15, width=1.2, length=5)
    if np.any(summary["time_sec_mean"] <= 0):
        raise ValueError("timings must be positive for a logarithmic y-axis")
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)

    method_handles = [Line2D([0], [0], color=METHOD_STYLE.get(method, ("#333333", method))[0],
                             linewidth=3.0 if method == "SparSROT" else (
                                 2.4 if method == "Dense-SROT" else 1.8
                             ),
                             alpha=1.0,
                             label=METHOD_STYLE.get(method, ("#333333", method))[1])
                      for method in present_methods]
    eps_handles = [Line2D([0], [0], color="black", marker=eps_style(epsilon)[0],
                          linestyle=eps_style(epsilon)[1], linewidth=2.2, markersize=7.4,
                          label=eps_label(epsilon)) for epsilon in present_epsilons]
    method_legend = ax.legend(handles=method_handles, loc="upper left", bbox_to_anchor=(0.02, 1.02),
                              frameon=True, fontsize=14, handlelength=2.2,
                              borderpad=0.45, labelspacing=0.45)
    ax.add_artist(method_legend)
    ax.legend(handles=eps_handles, loc="upper left", bbox_to_anchor=(0.38, 1.02),
              frameon=True, fontsize=14, handlelength=2.0,
              borderpad=0.45, labelspacing=0.45)
    return fig


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description="Create the SparSROT runtime-scaling figure.")
    out.add_argument("--raw", type=Path, required=True, help="Raw CSV produced by the runtime script.")
    out.add_argument("--out-dir", type=Path, default=Path("runtime_figures"))
    out.add_argument("--tag", type=str, default="main")
    out.add_argument("--time", choices=["cpu", "wall"], default="cpu")
    out.add_argument("--methods", type=str, default="Dense-SROT,Nys-SROT,PosFeat-SROT,Trunc-SROT,SparSROT")
    out.add_argument("--epsilons", type=str, default="0.1,0.01,0.001")
    out.add_argument("--min-n", type=int, default=None, help="Exclude sample sizes smaller than this value.")
    out.add_argument("--output-name", type=str, default=None, help="Override the output figure filename.")
    out.add_argument("--error-bars", action="store_true", help="Draw standard errors across repetitions.")
    return out


def main() -> None:
    args = parser().parse_args()
    methods, epsilons = parse_csv(args.methods), parse_csv(args.epsilons, float)
    metric = f"{args.time}_sec"
    raw = pd.read_csv(args.raw)
    if args.min_n is not None:
        raw = raw.loc[raw["n"] >= args.min_n].copy()
    raw = raw.loc[np.logical_or.reduce([np.isclose(raw["epsilon"], epsilon) for epsilon in epsilons])].copy()
    summary = aggregate(raw, metric)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / f"sparsrot_runtime_summary_{args.tag}.csv"
    summary.to_csv(summary_path, index=False)
    fig = plot(summary, methods, epsilons, metric, args.error_bars)
    fig.subplots_adjust(top=0.92, bottom=0.16, left=0.13, right=0.98)
    output_name = args.output_name or ("CPU_time.png" if args.time == "cpu" else f"sparsrot_runtime_{args.time}_{args.tag}.png")
    fig.savefig(
        args.out_dir / output_name,
        dpi=320,
        bbox_inches="tight",
    )
    print(f"wrote {summary_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
