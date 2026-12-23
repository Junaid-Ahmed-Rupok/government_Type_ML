"""Every figure in the README, drawn from saved reports, data and model."""

from __future__ import annotations

import json
import logging
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from govtype import config, data
from govtype.predictor import Predictor
from govtype.schema import BY_NAME, CLASSES

log = logging.getLogger(__name__)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#c9ced4"
RAMP = LinearSegmentedColormap.from_list("blues", ["#f7fafe", "#84b9f3", "#257de0", "#0e3d7e"])

STYLE: Any = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
}


def _read(name: str) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((config.REPORT_DIR / name).read_text())
    return result


def _save(fig: Figure, name: str, **kwargs: Any) -> None:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURE_DIR / f"{name}.png", dpi=160, **kwargs)
    plt.close(fig)
    log.info("wrote %s.png", name)


def _title(fig: Figure, title: str, subtitle: str) -> None:
    """Left-aligned headline with the takeaway, plus one line of context."""
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / height, title, fontsize=15, weight="bold", va="top")
    fig.text(0.02, 1 - 0.52 / height, subtitle, fontsize=10.5, color=MUTED, va="top")


def _landscape() -> tuple[np.ndarray, np.ndarray]:
    """Test rows on the two axes that best separate regimes (fitted on train)."""
    s = data.split(*data.load())
    lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=2))
    return lda.fit(s.X_train, s.y_train).transform(s.X_test), s.y_test


def hero(points: np.ndarray, y: np.ndarray) -> None:
    fig = plt.figure(figsize=(12.8, 4.6), facecolor="#101820")
    ax = fig.add_axes((0.42, 0.0, 0.58, 1.0))
    ax.set_axis_off()
    shown = {"Democracy": "#5aa2f2", "Autocracy": "#f47230", "Hybrid": "#1fd1ae"}
    rest = ~np.isin(y, [CLASSES.index(c) for c in shown])
    ax.scatter(points[rest, 0], points[rest, 1], s=11, color="#66788a", alpha=0.55, lw=0)
    for name, color in shown.items():
        ax.scatter(
            points[y == CLASSES.index(name), 0],
            points[y == CLASSES.index(name), 1],
            s=11,
            color=color,
            alpha=0.65,
            lw=0,
        )
    ax.margins(0.12)
    centres = {n: points[y == CLASSES.index(n)].mean(axis=0) for n in shown}
    for name, centre in centres.items():
        ax.annotate(
            name,
            centre,
            color="white",
            fontsize=12,
            weight="bold",
            ha="center",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#101820", "ec": "none", "alpha": 0.75},
        )
    fig.text(
        0.045,
        0.66,
        "Government type\nclassifier",
        color="white",
        fontsize=29,
        weight="bold",
        va="center",
        linespacing=1.1,
    )
    fig.text(
        0.045,
        0.34,
        "Seven regimes. Democracies are easy.\n"
        "For the rest, the model tells you\nwhen it isn't sure.",
        color="#b7c4d0",
        fontsize=13,
        va="center",
        linespacing=1.5,
    )
    _save(fig, "hero", facecolor=fig.get_facecolor())


def landscape(points: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.03, hspace=0.18, wspace=0.05)
    for ax, (i, name) in zip(axes.flat, enumerate(CLASSES), strict=False):
        mine = y == i
        ax.scatter(points[~mine, 0], points[~mine, 1], s=4, color=GREY, alpha=0.5, lw=0)
        ax.scatter(points[mine, 0], points[mine, 1], s=8, color=BLUE, alpha=0.7, lw=0)
        ax.set_title(f"{name}  ({mine.sum():,})")
        ax.set(xticks=[], yticks=[])
    axes.flat[-1].set_axis_off()
    axes.flat[-1].text(
        0.05,
        0.5,
        "Each dot is one test profile,\nplaced on the two axes that\n"
        "best separate the regimes.\n\nBlue: the named regime.\nGrey: everything else.",
        transform=axes.flat[-1].transAxes,
        va="center",
        color=MUTED,
    )
    _title(
        fig,
        "Democracy is an island. Military and theocratic regimes hide inside autocracy.",
        "Linear discriminant projection of the 3,000 held-out profiles",
    )
    _save(fig, "landscape")


def coverage(metrics: dict[str, Any]) -> None:
    one, per = (metrics[k]["per_class"] for k in ("conformal_marginal", "conformal_per_class"))
    names = sorted(CLASSES, key=lambda c: one[c]["coverage"], reverse=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.76, bottom=0.12)
    a = np.array([one[c]["coverage"] for c in names]) * 100
    b = np.array([per[c]["coverage"] for c in names]) * 100
    rows = np.arange(len(names))
    ax.hlines(rows, a, b, color=GREY, lw=2, zorder=1)
    ax.axvline(90, color=INK, lw=1.2)
    ax.text(89, -0.62, "90% target", ha="right", va="center", fontsize=9.5)
    ax.scatter(
        a,
        rows,
        s=95,
        color=ORANGE,
        edgecolor="white",
        lw=1.5,
        zorder=3,
        label="One shared threshold",
    )
    ax.scatter(
        b,
        rows,
        s=95,
        color=BLUE,
        edgecolor="white",
        lw=1.5,
        zorder=3,
        label="One threshold per regime (shipped)",
    )
    for r in rows[a < 60]:
        ax.annotate(f"{a[r]:.0f}%", (a[r], r), (0, 10), textcoords="offset points", ha="center")
        ax.annotate(
            f"{b[r]:.0f}%",
            (b[r], r),
            (14 if b[r] > 90 else -14, 10),
            textcoords="offset points",
            ha="center",
        )
    ax.set_yticks(rows, names)
    ax.set(xlim=(0, 103), ylim=(-0.95, len(names) - 0.5))
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.set_xlabel("How often the prediction set contains the true regime")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.01, 0.875),
        ncols=2,
        handletextpad=0.3,
    )
    _title(
        fig,
        "A 90% promise that quietly fails the rarest regimes, and the fix",
        f"Coverage by true regime on {metrics['n_test']:,} held-out profiles",
    )
    _save(fig, "coverage")


def confusion(metrics: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.2), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.81, bottom=0.14, wspace=0.05)
    rules = (("argmax", "Most likely regime"), ("balanced", "Balanced rule"))
    for ax, (key, label) in zip(axes, rules, strict=True):
        counts = np.array(metrics[key]["confusion"], dtype=float)
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=RAMP, vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(share):
            if v >= 0.005:
                ax.text(
                    c,
                    r,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if v > 0.5 else INK,
                    weight="bold" if r == c else "normal",
                )
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
        ax.grid(visible=False, which="major")
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(
            f"{label}: accuracy {metrics[key]['accuracy']:.1%}, "
            f"macro F1 {metrics[key]['macro_f1']:.2f}"
        )
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    _title(
        fig,
        "Giving up two points of accuracy finds far more of the rare regimes",
        "Each row shows where the regime's test profiles ended up",
    )
    _save(fig, "confusion")


def _dots(ax: Axes, names: list[str], cells: list[dict[str, float]], best: str) -> None:
    for i, (name, cell) in enumerate(zip(names, cells, strict=True)):
        color = BLUE if name == best else "#8a95a1"
        ax.errorbar(cell["mean"], i, xerr=2 * cell["se"], color=color, lw=2, zorder=2)
        ax.scatter(cell["mean"], i, s=70, color=color, edgecolor="white", lw=1.5, zorder=3)
    ax.grid(axis="y", visible=False)


def benchmark(experiments: dict[str, Any]) -> None:
    scores = {n: v for n, v in experiments["benchmark"].items() if n != "Majority class"}
    names = sorted(scores, key=lambda n: -scores[n]["log_loss"]["mean"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.78, bottom=0.12, wspace=0.08)
    _dots(axes[0], names, [scores[n]["log_loss"] for n in names], "XGBoost (tuned)")
    _dots(axes[1], names, [scores[n]["macro_f1"] for n in names], "XGBoost (tuned)")
    axes[0].set_xscale("log")
    axes[0].set_xticks([0.4, 0.5, 1, 2, 5, 10], ["0.4", "0.5", "1", "2", "5", "10"])
    axes[0].minorticks_off()
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_title("Log loss (lower is better, log scale)")
    axes[1].set_title("Macro F1 (higher is better)")
    _title(
        fig,
        "Tuned boosting gives the most trustworthy probabilities",
        "Five-fold cross-validation on the training split, bars show two standard errors",
    )
    _save(fig, "benchmark")


def ablation(experiments: dict[str, Any]) -> None:
    rows = sorted(experiments["ablation"], key=lambda r: r["only"]["accuracy"]["mean"])
    full = experiments["benchmark"]["XGBoost (tuned)"]["accuracy"]["mean"] * 100
    base = experiments["benchmark"]["Majority class"]["accuracy"]["mean"] * 100
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.subplots_adjust(left=0.33, right=0.96, top=0.76, bottom=0.12)
    pos = np.arange(len(rows))
    only = [r["only"]["accuracy"]["mean"] * 100 for r in rows]
    without = [r["without"]["accuracy"]["mean"] * 100 for r in rows]
    ax.hlines(pos, only, without, color=GREY, lw=2, zorder=1)
    ax.scatter(
        only,
        pos,
        s=95,
        color=BLUE,
        edgecolor="white",
        lw=1.5,
        zorder=3,
        label="Using only this group",
    )
    ax.scatter(
        without,
        pos,
        s=95,
        color=ORANGE,
        edgecolor="white",
        lw=1.5,
        zorder=3,
        label="Using everything else",
    )
    for value, text, side in (
        (base, "always guess\nDemocracy", "left"),
        (full, "all 38\ninputs", "left"),
    ):
        ax.axvline(value, color=INK, lw=1, zorder=0)
        ax.text(value + 0.6, -0.72, text, fontsize=9, ha=side, va="center")
    ax.set_yticks(pos, [f"{r['group']} ({r['n_features']})" for r in rows])
    ax.set(xlim=(30, 93), ylim=(-1.1, len(rows) - 0.5), xlabel="Cross-validated accuracy")
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="y", visible=False)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.01, 0.875),
        ncols=2,
        handletextpad=0.3,
    )
    _title(
        fig,
        "Regime indices do most of the work, but the rest still carries real signal",
        "Retraining with each group of inputs alone, then with that group removed",
    )
    _save(fig, "ablation")


def feature_curve(experiments: dict[str, Any]) -> None:
    curve = experiments["feature_curve"]
    chosen = len(experiments["selected_features"])
    k = np.array([r["k"] for r in curve])
    mean = np.array([r["log_loss"]["mean"] for r in curve])
    se = np.array([r["log_loss"]["se"] for r in curve])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.13)
    ax.fill_between(k, mean - 2 * se, mean + 2 * se, color=BLUE, alpha=0.15, lw=0)
    ax.plot(k, mean, color=BLUE, lw=2)
    ax.scatter(k, mean, s=45, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    at = mean[k == chosen][0]
    ax.annotate(
        f"{chosen} inputs shipped",
        (chosen, at),
        (chosen, at + 0.2),
        ha="center",
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 6},
    )
    ax.set(xlabel="Number of inputs, most important first", ylabel="Log loss", ylim=(0.3, None))
    _title(
        fig,
        f"{len(BY_NAME) - chosen} of the 38 inputs could go without hurting the model",
        "Ranking redone inside every fold, band shows two standard errors",
    )
    _save(fig, "feature_curve")


def drivers(top: int = 12) -> None:
    model = Predictor.load()
    names = [f.name for f in model.features]
    s = data.split(*data.load())
    booster = xgb.Booster(model_file=config.MODEL_DIR / "model.json")
    shap = booster.predict(xgb.DMatrix(s.X_test[names]), pred_contribs=True)[:, :, :-1]
    strength = np.abs(shap).mean(axis=0)
    order = np.argsort(-strength.mean(axis=0))[:top]
    grid = strength[:, order].T
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    fig.subplots_adjust(left=0.33, right=0.98, top=0.83, bottom=0.04)
    ax.imshow(grid, cmap=RAMP, aspect="auto", vmin=0)
    for (r, c), v in np.ndenumerate(grid):
        ax.text(
            c,
            r,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=9.5,
            color="white" if v > grid.max() * 0.5 else INK,
        )
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(top), [BY_NAME[names[i]].label for i in order])
    ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True)
    ax.set_yticks(np.arange(-0.5, top), minor=True)
    ax.grid(visible=False, which="major")
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    _title(
        fig,
        "What the model looks at for each regime",
        "Mean absolute SHAP contribution in log-odds on the test split, darker is stronger",
    )
    _save(fig, "drivers")


def run() -> None:
    """Redraw everything."""
    metrics, experiments = _read("metrics.json"), _read("experiments.json")
    with plt.rc_context(STYLE):
        points, y = _landscape()
        hero(points, y)
        landscape(points, y)
        coverage(metrics)
        confusion(metrics)
        benchmark(experiments)
        ablation(experiments)
        feature_curve(experiments)
        drivers()
