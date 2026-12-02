"""Figures for a finished benchmark directory. Importing this module selects Agg."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from bogqt.records import load_json


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def load_method_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if file_path.is_dir():
        file_path = file_path / "summary.json"
    payload = load_json(file_path)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "methods" in payload:
        return list(payload["methods"])
    raise ValueError(f"{file_path} does not contain benchmark method records")


def plot_results(
    records: list[dict[str, Any]],
    output: str | Path,
    profile_rows: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Write the figures that the available columns can support."""
    if not records:
        raise ValueError("No benchmark records to plot")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.json_normalize(records)
    written: list[str] = []
    written.extend(_save(folder, "error_vs_time.png", lambda ax: _error_vs_time(ax, frame)))
    written.extend(_save(folder, "cost_breakdown.png", lambda ax: _cost_breakdown(ax, frame)))
    if (
        "feature_size" in frame
        and "pilot_variance" in frame
        and frame["feature_size"].nunique(dropna=True) > 1
    ):
        written.extend(
            _save(
                folder, "variance_vs_feature_size.png", lambda ax: _variance_vs_features(ax, frame)
            )
        )
    if "guide_operator_error" in frame and frame["guide_operator_error"].notna().any():
        written.extend(
            _save(folder, "guide_error_vs_variance.png", lambda ax: _guide_error(ax, frame))
        )
    if frame["memory.rss_bytes"].notna().any() if "memory.rss_bytes" in frame else False:
        written.extend(_save(folder, "memory.png", lambda ax: _memory(ax, frame)))
    if profile_rows:
        profile = pd.DataFrame(profile_rows)
        written.extend(
            _save(folder, "throughput_vs_batch_size.png", lambda ax: _throughput(ax, profile))
        )
    frame.to_csv(folder / "plot_table.csv", index=False)
    written.append("plot_table.csv")
    return written


def _save(folder: Path, name: str, draw) -> list[str]:
    pyplot = _pyplot()
    figure, axis = pyplot.subplots(figsize=(7.0, 4.5))
    draw(axis)
    figure.tight_layout()
    figure.savefig(folder / name, dpi=140)
    pyplot.close(figure)
    return [name]


def _error_vs_time(axis, frame: pd.DataFrame) -> None:
    time_column = (
        "single_answer_seconds" if "single_answer_seconds" in frame else "preparation_seconds"
    )
    for method, group in frame.groupby("method"):
        reached = group["reached_target"] if "reached_target" in group else True
        axis.scatter(group[time_column], group["rmse"], label=str(method), marker="o")
        missed = group.loc[reached == False]  # noqa: E712
        if not missed.empty:
            axis.scatter(missed[time_column], missed["rmse"], marker="x", s=80, c="black")
    if "target_absolute_rmse" in frame:
        axis.axhline(
            float(frame["target_absolute_rmse"].iloc[0]), color="gray", linestyle="--", linewidth=1
        )
    axis.set_xlabel("Single-answer wall time (s)")
    axis.set_ylabel("RMSE")
    axis.set_title("Error versus single-answer time")
    axis.legend(fontsize=8)


def _cost_breakdown(axis, frame: pd.DataFrame) -> None:
    names = frame["method"].astype(str)
    preparation = frame.get("preparation_seconds", 0.0)
    sampling = frame.get("cold_start_sampling_seconds", 0.0)
    axis.bar(names, preparation, label="preparation")
    axis.bar(names, sampling, bottom=preparation, label="cold-start sampling")
    axis.set_ylabel("Seconds")
    axis.set_title("Single-answer cost")
    axis.tick_params(axis="x", rotation=30)
    axis.legend(fontsize=8)


def _variance_vs_features(axis, frame: pd.DataFrame) -> None:
    axis.scatter(frame["feature_size"], frame["pilot_variance"])
    for _, row in frame.iterrows():
        axis.annotate(str(row["method"]), (row["feature_size"], row["pilot_variance"]), fontsize=7)
    axis.set_xlabel("Feature count")
    axis.set_ylabel("Pilot trajectory variance")
    axis.set_title("Variance versus guide size")


def _guide_error(axis, frame: pd.DataFrame) -> None:
    axis.scatter(frame["guide_operator_error"], frame["pilot_variance"])
    axis.set_xlabel("Guide operator-norm error")
    axis.set_ylabel("Pilot trajectory variance")
    axis.set_title("Guide error versus variance")


def _memory(axis, frame: pd.DataFrame) -> None:
    rss = frame["memory.rss_bytes"] / (1024**2)
    axis.bar(frame["method"].astype(str), rss)
    axis.set_ylabel("RSS (MiB)")
    axis.set_title("Process resident memory after production")
    axis.tick_params(axis="x", rotation=30)


def _throughput(axis, profile: pd.DataFrame) -> None:
    for method, group in profile.groupby("method"):
        axis.plot(
            group["batch_size"], group["trajectories_per_second"], marker="o", label=str(method)
        )
    axis.set_xlabel("Device batch size")
    axis.set_ylabel("Trajectories per second")
    axis.set_title("Throughput versus batch size")
    axis.legend(fontsize=8)
