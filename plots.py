"""Turn the experiment's aggregate CSVs into figures for the report."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import networkx as nx
import numpy as np
import pandas as pd


COLORS = {
    "Logistic regression": "#505d73",
    "Random forest": "#76489d",
    "TabPFN": "#b45b14",
    "TabPFN v1": "#b45b14",
    "BIC single": "#329d99",
    "BIC bootstrap": "#11726b",
    "BDeu single": "#648fcd",
    "BDeu bootstrap": "#234e95",
}


def save(fig, directory, name, note):
    fig.text(0.035, 0.025, note, color="#475569", fontsize=9)
    fig.set_layout_engine("tight", rect=(0.015, 0.10, 0.985, 0.97))
    destination = directory / name
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Wrote {destination}")


def plot_calibration(frame, output):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect calibration")
    for model, rows in frame.groupby("model", sort=False):
        rows = rows.sort_values("mean_predicted")
        ax.plot(
            rows["mean_predicted"], rows["observed"],
            label=model, color=COLORS.get(model), marker="o", markersize=4,
        )
    ax.set(
        title="Calibration on held-out rows", xlabel="Mean predicted probability",
        ylabel="Observed fraction with heart disease", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(alpha=0.23)
    save(fig, output, "calibration.png", "Points summarise bins of held-out predictions. Small bins can be noisy.")


def plot_stability(frame, output):
    nodes = list(dict.fromkeys([*frame["source"], *frame["target"]]))
    groups = list(frame.groupby("model", sort=False))
    fig, axs = plt.subplots(1, len(groups), squeeze=False, figsize=(7 * len(groups) + 1, 7))
    for ax, (model, rows) in zip(axs.flat, groups):
        matrix = rows.pivot(index="source", columns="target", values="frequency")
        matrix = matrix.reindex(index=nodes, columns=nodes).fillna(0)
        masked = np.ma.array(matrix.to_numpy(), mask=np.eye(len(nodes), dtype=bool))
        image = ax.imshow(masked, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(nodes)), nodes, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(nodes)), nodes, fontsize=8)
        ax.set(title=model, xlabel="Target node", ylabel="Source node")
        fig.colorbar(image, ax=ax, shrink=0.75, format=PercentFormatter(xmax=1))
    fig.suptitle("How often each directed edge reappears", fontsize=15)
    save(fig, output, "edge_stability.png", "An edge points from row to column. Frequencies describe repeatability, not causality.")


def plot_networks(edges, stability, output):
    nodes = list(dict.fromkeys([*stability["source"], *stability["target"]]))
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    for ax, method in zip(axs, ("BIC", "BDeu")):
        model = f"{method} single"
        rows = edges[edges["model"] == model]
        graph = nx.DiGraph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from(rows[["source", "target"]].itertuples(index=False, name=None))
        layout = nx.circular_layout(graph)
        nx.draw_networkx(
            graph, layout, ax=ax, node_size=1550, font_size=8, font_color="#0f172a",
            node_color=["#fbbc81" if node in {"disease", "heart_disease", "target", "num", "diagnosis"} else "#e4eef7" for node in graph],
            edge_color="#475569", arrowsize=17, connectionstyle="arc3,rad=0.04",
        )
        ax.set_title(f"{method}: {len(graph.edges)} directed edges")
        ax.set_axis_off()
    fig.suptitle("Single structures learned from the first fold", fontsize=15)
    save(fig, output, "bayesian_networks.png", "Orange marks the prediction target. Arrows show learned dependencies, not causes.")


def plot_disagreement(frame, output):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for model, rows in frame.groupby("model", sort=False):
        rows = rows.sort_values("mean_std")
        for ax, metric in zip(axs, ("mean_abs_error", "error_rate")):
            ax.plot(
                rows["mean_std"], rows[metric], label=model, color=COLORS.get(model),
                marker="o", markersize=5,
            )
    axs[0].set(title="Probability error", ylabel="Mean absolute probability error")
    axs[1].set(title="Classification error", ylabel="Error rate")
    for ax in axs:
        ax.set_xlabel("Mean standard deviation across bootstrap predictions")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.23)
    axs[0].legend(loc="best", frameon=False, fontsize=9)
    fig.suptitle("Does more model disagreement mean larger errors?", fontsize=14)
    save(fig, output, "predictive_disagreement.png", "Each point summarises a disagreement bin. The association does not imply a cause.")


def plot_metrics(frame, output):
    metrics = {
        "roc_auc": "ROC AUC (higher is better)", "brier": "Brier score (lower is better)",
        "log_loss": "Log loss (lower is better)", "seconds": "Summed fit and predict time (s)",
    }
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for ax, (metric, label) in zip(axs.flat, metrics.items()):
        bars = ax.barh(
            frame["model"], frame[metric],
            color=[COLORS.get(model, "#64748b") for model in frame["model"]],
        )
        if metric != "seconds":
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
        ax.margins(x=0.16)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.23)
        if metric in {"roc_auc", "brier"}:
            ax.set_xlim(0, 1)
    axs[0, 0].invert_yaxis()
    fig.suptitle("Model comparison on the same cross-validation splits", fontsize=15)
    save(fig, output, "model_comparison.png", "Times sum model jobs, not parallel wall time. Scores use held-out predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, help="Figure directory (defaults to --results)")
    args = parser.parse_args()
    output = args.output or args.results
    output.mkdir(parents=True, exist_ok=True)
    try:
        calibration = pd.read_csv(args.results / "calibration.csv")
        edges = pd.read_csv(args.results / "single_networks.csv")
        stability = pd.read_csv(args.results / "edge_stability.csv")
        disagreement = pd.read_csv(args.results / "disagreement.csv")
        metrics = pd.read_csv(args.results / "metrics.csv")
    except FileNotFoundError as exc:
        parser.error(f"Missing {exc.filename}. Run the experiment first.")
    plot_calibration(calibration, output)
    plot_stability(stability, output)
    plot_networks(edges, stability, output)
    plot_disagreement(disagreement, output)
    plot_metrics(metrics, output)


if __name__ == "__main__":
    main()
