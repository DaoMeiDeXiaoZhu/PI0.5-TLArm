#!/usr/bin/env python3
"""Diagnose gripper action labels and PI0.5 gripper predictions.

The gripper action contract used by this project is:
  open  = 1
  close = 0

This script checks whether action[6] behaves like a persistent gripper state
or like a momentary button command, and optionally compares offline prediction
frames against recorded labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import statistics
from typing import Any

import pandas as pd


PIPELINE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_pick_place_state10"
DEFAULT_OUTPUT_ROOT = PIPELINE_ROOT / "runs" / "single_arm_pick_place" / "gripper_diagnostics"


@dataclass
class Transition:
    frame: int
    event: str


@dataclass
class Segment:
    state: str
    start_frame: int
    end_frame: int
    length: int


@dataclass
class EpisodeLabelReport:
    episode_index: int
    frames: int
    first_frame: int
    last_frame: int
    start_state: str
    end_state: str
    closed_frames: int
    closed_ratio: float
    transition_count: int
    transitions: list[Transition]
    closed_segments: list[Segment]
    max_closed_run: int
    ambiguous_values: int
    out_of_range_values: int
    flags: list[str]


@dataclass
class OfflineEpisodeReport:
    episode_index: int
    frames: int
    target_transition_count: int
    pred_transition_count: int
    target_transitions: list[Transition]
    pred_transitions: list[Transition]
    gripper_binary_accuracy: float
    target_first_close_frame: int | None
    pred_first_close_frame: int | None
    first_close_error_frames: int | None
    target_release_frame: int | None
    pred_release_frame: int | None
    release_error_frames: int | None
    false_close_frames: int
    missed_close_frames: int
    transport_closed_accuracy: float | None
    post_release_open_accuracy: float | None
    flags: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--offline-frames",
        type=Path,
        action="append",
        default=[],
        help="Optional offline replay frames.jsonl. Can be passed multiple times.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--max-clean-transitions",
        type=int,
        default=3,
        help="Episodes with more target gripper transitions are flagged.",
    )
    parser.add_argument(
        "--min-sustained-closed-frames",
        type=int,
        default=10,
        help="Closed runs shorter than this are suspicious for state labels.",
    )
    parser.add_argument(
        "--sustained-event-frames",
        type=int,
        default=3,
        help="Consecutive frames required to count close/release timing events.",
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def state_from_value(value: float) -> bool:
    return float(value) < 0.5


def state_name(closed: bool) -> str:
    return "close" if closed else "open"


def transitions_from_sequence(frames: list[int], closed: list[bool]) -> list[Transition]:
    if not frames:
        return []
    result: list[Transition] = []
    prev = closed[0]
    for frame, current in zip(frames[1:], closed[1:], strict=True):
        if current != prev:
            result.append(Transition(int(frame), state_name(current)))
            prev = current
    return result


def segments_from_sequence(frames: list[int], closed: list[bool]) -> list[Segment]:
    if not frames:
        return []
    result: list[Segment] = []
    start_index = 0
    current = closed[0]
    for index, value in enumerate(closed[1:], start=1):
        if value == current:
            continue
        result.append(
            Segment(
                state=state_name(current),
                start_frame=int(frames[start_index]),
                end_frame=int(frames[index - 1]),
                length=index - start_index,
            )
        )
        start_index = index
        current = value
    result.append(
        Segment(
            state=state_name(current),
            start_frame=int(frames[start_index]),
            end_frame=int(frames[-1]),
            length=len(frames) - start_index,
        )
    )
    return result


def first_sustained_state(frames: list[int], closed: list[bool], target: bool, run: int) -> int | None:
    count = 0
    start_frame: int | None = None
    for frame, value in zip(frames, closed, strict=True):
        if value == target:
            if count == 0:
                start_frame = int(frame)
            count += 1
            if count >= run:
                return start_frame
        else:
            count = 0
            start_frame = None
    return None


def first_sustained_release_after(
    frames: list[int], closed: list[bool], close_frame: int | None, run: int
) -> int | None:
    if close_frame is None:
        return None
    filtered = [(frame, value) for frame, value in zip(frames, closed, strict=True) if frame > close_frame]
    if not filtered:
        return None
    return first_sustained_state(
        [frame for frame, _ in filtered],
        [value for _, value in filtered],
        False,
        run,
    )


def read_dataset_rows(dataset_root: Path) -> dict[int, list[tuple[int, float]]]:
    files = sorted((dataset_root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")
    episodes: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for file in files:
        df = pd.read_parquet(file, columns=["episode_index", "frame_index", "action"])
        for row in df.itertuples(index=False):
            action = list(row.action)
            if len(action) < 7:
                raise RuntimeError(f"Expected action[7] in {file}, got {len(action)}")
            episodes[int(row.episode_index)].append((int(row.frame_index), float(action[6])))
    for rows in episodes.values():
        rows.sort(key=lambda item: item[0])
    return dict(sorted(episodes.items()))


def build_label_report(
    episode_index: int,
    rows: list[tuple[int, float]],
    max_clean_transitions: int,
    min_sustained_closed_frames: int,
) -> EpisodeLabelReport:
    frames = [frame for frame, _ in rows]
    values = [value for _, value in rows]
    closed = [state_from_value(value) for value in values]
    transitions = transitions_from_sequence(frames, closed)
    segments = segments_from_sequence(frames, closed)
    closed_segments = [segment for segment in segments if segment.state == "close"]
    max_closed_run = max((segment.length for segment in closed_segments), default=0)
    ambiguous = sum(1 for value in values if 0.3 < value < 0.7)
    out_of_range = sum(1 for value in values if value < -1.0e-6 or value > 1.0 + 1.0e-6)

    flags: list[str] = []
    if not closed_segments:
        flags.append("no_close_segment")
    if closed_segments and max_closed_run < min_sustained_closed_frames:
        flags.append("closed_run_too_short_possible_momentary_command")
    if len(transitions) > max_clean_transitions:
        flags.append("too_many_gripper_transitions")
    if len(transitions) < 2:
        flags.append("missing_open_close_open_pattern")
    if closed[0]:
        flags.append("starts_closed")
    if closed[-1]:
        flags.append("ends_closed")
    if ambiguous:
        flags.append("ambiguous_non_binary_values")
    if out_of_range:
        flags.append("out_of_range_values")

    return EpisodeLabelReport(
        episode_index=episode_index,
        frames=len(rows),
        first_frame=int(frames[0]),
        last_frame=int(frames[-1]),
        start_state=state_name(closed[0]),
        end_state=state_name(closed[-1]),
        closed_frames=sum(closed),
        closed_ratio=sum(closed) / len(closed),
        transition_count=len(transitions),
        transitions=transitions,
        closed_segments=closed_segments,
        max_closed_run=max_closed_run,
        ambiguous_values=ambiguous,
        out_of_range_values=out_of_range,
        flags=flags,
    )


def read_offline_frames(path: Path) -> dict[int, list[dict[str, Any]]]:
    episodes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            episodes[int(row["episode_index"])].append(row)
    for rows in episodes.values():
        rows.sort(key=lambda item: int(item["frame_index"]))
    return dict(sorted(episodes.items()))


def build_offline_report(
    episode_index: int,
    rows: list[dict[str, Any]],
    max_clean_transitions: int,
    sustained_event_frames: int,
) -> OfflineEpisodeReport:
    frames = [int(row["frame_index"]) for row in rows]
    target_closed = [state_from_value(float(row["recorded_action"][6])) for row in rows]
    pred_closed = [state_from_value(float(row["predicted_action"][6])) for row in rows]
    target_transitions = transitions_from_sequence(frames, target_closed)
    pred_transitions = transitions_from_sequence(frames, pred_closed)
    matches = [target == pred for target, pred in zip(target_closed, pred_closed, strict=True)]

    target_close = first_sustained_state(frames, target_closed, True, sustained_event_frames)
    pred_close = first_sustained_state(frames, pred_closed, True, sustained_event_frames)
    target_release = first_sustained_release_after(
        frames, target_closed, target_close, sustained_event_frames
    )
    pred_release = first_sustained_release_after(
        frames, pred_closed, pred_close, sustained_event_frames
    )

    target_closed_count = sum(target_closed)
    false_close_frames = sum((not target) and pred for target, pred in zip(target_closed, pred_closed, strict=True))
    missed_close_frames = sum(target and (not pred) for target, pred in zip(target_closed, pred_closed, strict=True))
    transport_acc = None
    if target_closed_count:
        transport_acc = sum(target and pred for target, pred in zip(target_closed, pred_closed, strict=True)) / target_closed_count
    post_release_open_acc = None
    if target_release is not None:
        post_release = [
            not pred
            for frame, pred in zip(frames, pred_closed, strict=True)
            if frame >= target_release
        ]
        if post_release:
            post_release_open_acc = sum(post_release) / len(post_release)

    flags: list[str] = []
    if len(target_transitions) > max_clean_transitions:
        flags.append("target_too_many_transitions")
    if len(pred_transitions) > max_clean_transitions:
        flags.append("pred_too_many_transitions")
    if target_close is not None and pred_close is None:
        flags.append("missed_sustained_close")
    if target_release is not None and pred_release is None:
        flags.append("missed_sustained_release")
    if false_close_frames:
        flags.append("false_close_frames")
    if missed_close_frames:
        flags.append("missed_close_frames")

    return OfflineEpisodeReport(
        episode_index=episode_index,
        frames=len(rows),
        target_transition_count=len(target_transitions),
        pred_transition_count=len(pred_transitions),
        target_transitions=target_transitions,
        pred_transitions=pred_transitions,
        gripper_binary_accuracy=sum(matches) / len(matches),
        target_first_close_frame=target_close,
        pred_first_close_frame=pred_close,
        first_close_error_frames=None
        if target_close is None or pred_close is None
        else pred_close - target_close,
        target_release_frame=target_release,
        pred_release_frame=pred_release,
        release_error_frames=None
        if target_release is None or pred_release is None
        else pred_release - target_release,
        false_close_frames=false_close_frames,
        missed_close_frames=missed_close_frames,
        transport_closed_accuracy=transport_acc,
        post_release_open_accuracy=post_release_open_acc,
        flags=flags,
    )


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(to_jsonable(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def maybe_write_plots(output_dir: Path, offline_path: Path, episodes: dict[int, list[dict[str, Any]]]) -> None:
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Plotting skipped: {exc}")
        return

    plot_dir = output_dir / f"plots_{offline_path.stem}"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for episode_index, rows in episodes.items():
        frames = [int(row["frame_index"]) for row in rows]
        target = [float(row["recorded_action"][6]) for row in rows]
        pred = [float(row["predicted_action"][6]) for row in rows]
        plt.figure(figsize=(12, 3))
        plt.plot(frames, target, label="target_action6", linewidth=2)
        plt.plot(frames, pred, label="pred_action6", linewidth=1.5)
        plt.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
        plt.ylim(-0.1, 1.1)
        plt.xlabel("frame_index")
        plt.ylabel("gripper command")
        plt.title(f"{offline_path.parent.name} episode {episode_index}")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(plot_dir / f"episode_{episode_index:04d}.png")
        plt.close()


def summarize_label_reports(reports: list[EpisodeLabelReport]) -> dict[str, Any]:
    transition_counts = [report.transition_count for report in reports]
    closed_runs = [report.max_closed_run for report in reports]
    flagged = [report for report in reports if report.flags]
    return {
        "episodes": len(reports),
        "flagged_episodes": len(flagged),
        "transition_count_mean": statistics.fmean(transition_counts) if transition_counts else 0.0,
        "transition_count_max": max(transition_counts, default=0),
        "max_closed_run_median": statistics.median(closed_runs) if closed_runs else 0,
        "episodes_with_no_close": sum("no_close_segment" in report.flags for report in reports),
        "episodes_with_too_many_transitions": sum(
            "too_many_gripper_transitions" in report.flags for report in reports
        ),
        "episodes_possible_momentary_command": sum(
            "closed_run_too_short_possible_momentary_command" in report.flags
            for report in reports
        ),
    }


def summarize_offline_reports(reports: list[OfflineEpisodeReport]) -> dict[str, Any]:
    accuracies = [report.gripper_binary_accuracy for report in reports]
    close_errors = [
        report.first_close_error_frames for report in reports if report.first_close_error_frames is not None
    ]
    release_errors = [
        report.release_error_frames for report in reports if report.release_error_frames is not None
    ]
    return {
        "episodes": len(reports),
        "flagged_episodes": sum(1 for report in reports if report.flags),
        "gripper_binary_accuracy_mean": statistics.fmean(accuracies) if accuracies else None,
        "first_close_error_median_frames": statistics.median(close_errors) if close_errors else None,
        "release_error_median_frames": statistics.median(release_errors) if release_errors else None,
        "false_close_frames_total": sum(report.false_close_frames for report in reports),
        "missed_close_frames_total": sum(report.missed_close_frames for report in reports),
        "episodes_pred_too_many_transitions": sum(
            "pred_too_many_transitions" in report.flags for report in reports
        ),
    }


def write_markdown(
    path: Path,
    label_reports: list[EpisodeLabelReport],
    offline_results: dict[str, list[OfflineEpisodeReport]],
) -> None:
    label_summary = summarize_label_reports(label_reports)
    lines = [
        "# Gripper Behavior Diagnostics",
        "",
        "## Dataset Labels",
        "",
        f"- episodes: {label_summary['episodes']}",
        f"- flagged_episodes: {label_summary['flagged_episodes']}",
        f"- transition_count_mean: {label_summary['transition_count_mean']:.3f}",
        f"- transition_count_max: {label_summary['transition_count_max']}",
        f"- max_closed_run_median: {label_summary['max_closed_run_median']}",
        f"- episodes_with_no_close: {label_summary['episodes_with_no_close']}",
        f"- episodes_with_too_many_transitions: {label_summary['episodes_with_too_many_transitions']}",
        f"- episodes_possible_momentary_command: {label_summary['episodes_possible_momentary_command']}",
        "",
        "Flagged dataset episodes:",
        "",
        "| episode | frames | transitions | closed_ratio | max_closed_run | flags |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for report in label_reports:
        if not report.flags:
            continue
        lines.append(
            f"| {report.episode_index} | {report.frames} | {report.transition_count} | "
            f"{report.closed_ratio:.3f} | {report.max_closed_run} | {', '.join(report.flags)} |"
        )

    for name, reports in offline_results.items():
        summary = summarize_offline_reports(reports)
        lines.extend(
            [
                "",
                f"## Offline Predictions: {name}",
                "",
                f"- episodes: {summary['episodes']}",
                f"- flagged_episodes: {summary['flagged_episodes']}",
                f"- gripper_binary_accuracy_mean: {summary['gripper_binary_accuracy_mean']}",
                f"- first_close_error_median_frames: {summary['first_close_error_median_frames']}",
                f"- release_error_median_frames: {summary['release_error_median_frames']}",
                f"- false_close_frames_total: {summary['false_close_frames_total']}",
                f"- missed_close_frames_total: {summary['missed_close_frames_total']}",
                f"- episodes_pred_too_many_transitions: {summary['episodes_pred_too_many_transitions']}",
                "",
                "| episode | acc | target_trans | pred_trans | close_err | release_err | false_close | missed_close | flags |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for report in reports:
            lines.append(
                f"| {report.episode_index} | {report.gripper_binary_accuracy:.3f} | "
                f"{report.target_transition_count} | {report.pred_transition_count} | "
                f"{report.first_close_error_frames} | {report.release_error_frames} | "
                f"{report.false_close_frames} | {report.missed_close_frames} | "
                f"{', '.join(report.flags)} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = args.dataset_root.expanduser().resolve()
    episodes = read_dataset_rows(dataset_root)
    label_reports = [
        build_label_report(
            episode_index,
            rows,
            args.max_clean_transitions,
            args.min_sustained_closed_frames,
        )
        for episode_index, rows in episodes.items()
    ]
    label_summary = summarize_label_reports(label_reports)
    write_json(output_dir / "dataset_gripper_report.json", label_reports)
    write_json(output_dir / "dataset_gripper_summary.json", label_summary)
    write_csv(
        output_dir / "dataset_gripper_episodes.csv",
        [
            {
                "episode_index": report.episode_index,
                "frames": report.frames,
                "transition_count": report.transition_count,
                "closed_ratio": report.closed_ratio,
                "max_closed_run": report.max_closed_run,
                "ambiguous_values": report.ambiguous_values,
                "flags": ";".join(report.flags),
                "transitions": ";".join(f"{item.frame}:{item.event}" for item in report.transitions),
            }
            for report in label_reports
        ],
    )

    offline_results: dict[str, list[OfflineEpisodeReport]] = {}
    for offline_path in args.offline_frames:
        offline_path = offline_path.expanduser().resolve()
        offline_episodes = read_offline_frames(offline_path)
        reports = [
            build_offline_report(
                episode_index,
                rows,
                args.max_clean_transitions,
                args.sustained_event_frames,
            )
            for episode_index, rows in offline_episodes.items()
        ]
        name = offline_path.parent.name
        offline_results[name] = reports
        write_json(output_dir / f"{name}_offline_gripper_report.json", reports)
        write_json(output_dir / f"{name}_offline_gripper_summary.json", summarize_offline_reports(reports))
        write_csv(
            output_dir / f"{name}_offline_gripper_episodes.csv",
            [
                {
                    "episode_index": report.episode_index,
                    "frames": report.frames,
                    "gripper_binary_accuracy": report.gripper_binary_accuracy,
                    "target_transition_count": report.target_transition_count,
                    "pred_transition_count": report.pred_transition_count,
                    "first_close_error_frames": report.first_close_error_frames,
                    "release_error_frames": report.release_error_frames,
                    "false_close_frames": report.false_close_frames,
                    "missed_close_frames": report.missed_close_frames,
                    "transport_closed_accuracy": report.transport_closed_accuracy,
                    "post_release_open_accuracy": report.post_release_open_accuracy,
                    "flags": ";".join(report.flags),
                    "target_transitions": ";".join(
                        f"{item.frame}:{item.event}" for item in report.target_transitions
                    ),
                    "pred_transitions": ";".join(
                        f"{item.frame}:{item.event}" for item in report.pred_transitions
                    ),
                }
                for report in reports
            ],
        )
        if not args.no_plots:
            maybe_write_plots(output_dir, offline_path, offline_episodes)

    write_markdown(output_dir / "gripper_diagnostics_report.md", label_reports, offline_results)

    print(f"Dataset episodes: {label_summary['episodes']}")
    print(f"Flagged dataset episodes: {label_summary['flagged_episodes']}")
    print(f"Too many target transitions: {label_summary['episodes_with_too_many_transitions']}")
    print(f"Possible momentary command labels: {label_summary['episodes_possible_momentary_command']}")
    for name, reports in offline_results.items():
        summary = summarize_offline_reports(reports)
        print(
            f"Offline {name}: episodes={summary['episodes']}, "
            f"acc_mean={summary['gripper_binary_accuracy_mean']}, "
            f"close_err_median={summary['first_close_error_median_frames']}, "
            f"release_err_median={summary['release_error_median_frames']}, "
            f"pred_too_many_transitions={summary['episodes_pred_too_many_transitions']}"
        )
    print(f"Report: {output_dir / 'gripper_diagnostics_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
