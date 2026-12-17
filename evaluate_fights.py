
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def load_json(path):
    with Path(path).open(encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list: {path}")

    return records


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def seconds(value):
    value = float(value)

    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid video timestamp: {value}")

    return value


def delay_stats(values):

    if not values:
        return {
            "count": 0,
            "mean_s": None,
            "median_s": None,
            "p95_s": None,
            "min_s": None,
            "max_s": None
        }

    ordered = sorted(values)

    pos = 0.95 * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)

    p95 = ordered[lo] + (
        pos - lo
    ) * (ordered[hi] - ordered[lo])

    return {
        "count": len(values),
        "mean_s": mean(values),
        "median_s": median(values),
        "p95_s": p95,
        "min_s": min(values),
        "max_s": max(values)
    }


def read_prediction_states(predictions):

    # Group predictions by camera
    grouped = defaultdict(list)

    for record in predictions:
        grouped[record["camera_id"]].append(record)

    outcomes = {}

    for camera, records in grouped.items():

        records.sort(
            key=lambda r: seconds(r["timestamp"])
        )

        pending = None
        previous_time = -1

        for record in records:

            timestamp = seconds(record["timestamp"])

            if timestamp <= previous_time:
                raise ValueError(
                    f"Duplicate/non-increasing prediction times: {camera}"
                )

            previous_time = timestamp
            state = record["confirmed_fight"]

            if state is not None and type(state) is not bool:
                raise ValueError(
                    "confirmed_fight must be true, false or null"
                )

            # A new fight was confirmed
            if record["alert"]:

                if state is not True:
                    raise ValueError(
                        "An alert must have confirmed_fight=true"
                    )

                if pending is not None:
                    outcomes[pending] = (
                        None,
                        "new_alert_before_observed_end"
                    )

                pending = (
                    camera,
                    int(record["frame_id"])
                )

                outcomes[pending] = (
                    None,
                    "end_not_observed_before_eof"
                )

            # Footage interrupted or clip rejected
            elif pending is not None and state is None:

                outcomes[pending] = (
                    None,
                    "interrupted_or_rejected_clip"
                )

                pending = None

            # Fight ended
            elif pending is not None and state is False:

                outcomes[pending] = (
                    timestamp,
                    "observed"
                )

                pending = None

    return outcomes


def evaluate(
    ground_truth,
    events,
    predictions,
    early_tolerance,
    late_tolerance,
    exit_grace
):

    # Prepare ground-truth events
    gt = []

    for i, record in enumerate(ground_truth):

        if record.get("event_type", "fight") != "fight":
            continue

        start = seconds(record["start_time_s"])
        end = seconds(record["end_time_s"])

        if end <= start:
            raise ValueError(
                "Ground truth must have end_time_s > start_time_s"
            )

        gt.append({
            "id": record.get("event_id", f"GT{i+1:03d}"),
            "camera": record["camera_id"],
            "start": start,
            "end": end,
            "censored": bool(record.get("end_censored", False))
        })

    gt.sort(
        key=lambda g: (g["camera"], g["start"], g["end"])
    )

    # Validate non-overlapping scene-level annotations
    for previous, current in zip(gt, gt[1:]):

        if (
            previous["camera"] == current["camera"]
            and current["start"] < previous["end"]
        ):
            raise ValueError(
                "Overlapping ground-truth fights on one camera: "
                "merge them into scene-level fight intervals first"
            )

    # Prepare generated alerts
    alerts = []

    for i, record in enumerate(events):

        if record.get("event_type", "fight") != "fight":
            continue

        start = seconds(record["start_time_s"])
        confirmed = seconds(record["confirmed_time_s"])

        if start > confirmed:
            raise ValueError(
                "Alert start_time_s exceeds confirmed_time_s"
            )

        alerts.append({
            "id": i + 1,
            "camera": record["camera_id"],
            "start": start,
            "confirmed": confirmed,
            "frame": int(record["confirmed_frame"]),
            "probability": record.get("fight_prob")
        })

    alerts.sort(
        key=lambda a: (
            a["camera"],
            a["confirmed"],
            a["frame"]
        )
    )

    # Retrieve fight termination timestamps
    terminations = read_prediction_states(predictions)

    # Verify that events and predictions belong to the same run
    prediction_alerts = {
        (
            p["camera_id"],
            int(p["frame_id"])
        ): seconds(p["timestamp"])
        for p in predictions
        if p["alert"]
    }

    event_keys = {
        (a["camera"], a["frame"])
        for a in alerts
    }

    if (
        len(event_keys) != len(alerts)
        or event_keys != set(prediction_alerts)
    ):
        raise ValueError(
            "events.json and predictions.jsonl contain different alerts"
        )

    for a in alerts:

        if not math.isclose(
            a["confirmed"],
            prediction_alerts[(a["camera"], a["frame"])],
            rel_tol=0,
            abs_tol=1e-6
        ):
            raise ValueError(
                "Event timestamp does not match its prediction record"
            )

    # Latest acceptable alert time
    def deadline(g):
        return min(
            g["start"] + late_tolerance,
            g["end"] + exit_grace
        )

    # One-to-one event matching
    unmatched = set(range(len(gt)))
    rows = []

    for a in alerts:

        candidates = [
            i for i in unmatched
            if gt[i]["camera"] == a["camera"]
            and (
                gt[i]["start"] - early_tolerance
                <= a["confirmed"]
                <= deadline(gt[i])
            )
        ]

        row = {
            "camera_id": a["camera"],
            "alert_id": a["id"],
            "first_positive_time_s": a["start"],
            "confirmed_time_s": a["confirmed"],
            "fight_prob": a["probability"]
        }

        # False positive
        if not candidates:

            row.update(
                result="FP",
                termination_status="not_matched"
            )

            rows.append(row)
            continue

        # Select eligible ground truth with earliest deadline
        i = min(
            candidates,
            key=lambda j: (
                deadline(gt[j]),
                gt[j]["start"],
                j
            )
        )

        unmatched.remove(i)
        g = gt[i]

        end, end_status = terminations.get(
            (a["camera"], a["frame"]),
            (None, "not_logged")
        )

        # Check whether termination can be evaluated reliably
        if g["censored"]:

            end_status = "ground_truth_end_censored"

        elif end is not None and any(
            other["camera"] == g["camera"]
            and g["start"] < other["start"] <= end
            for other in gt
        ):

            end_status = "another_fight_before_deactivation"

        # True positive
        row.update(
            result="TP",
            event_id=g["id"],
            gt_start_time_s=g["start"],
            gt_end_time_s=g["end"],
            confirmation_delay_s=(
                a["confirmed"] - g["start"]
            ),
            alert_after_fight_end=(
                a["confirmed"] >= g["end"]
            ),
            deactivated_time_s=end,
            termination_status=end_status,
            termination_delay_s=(
                end - g["end"]
                if end_status == "observed"
                else None
            )
        )

        rows.append(row)

    # False negatives
    for i in sorted(unmatched):

        g = gt[i]

        rows.append({
            "result": "FN",
            "camera_id": g["camera"],
            "event_id": g["id"],
            "gt_start_time_s": g["start"],
            "gt_end_time_s": g["end"],
            "termination_status": "not_detected"
        })

    # Accuracy metrics
    tp = sum(r["result"] == "TP" for r in rows)
    fp = sum(r["result"] == "FP" for r in rows)
    fn = sum(r["result"] == "FN" for r in rows)

    precision = (
        tp / (tp + fp)
        if tp + fp else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else None
    )

    valid = sum(
        p["fight_prob"] is not None
        for p in predictions
    )

    summary = {
        "ground_truth_events": len(gt),
        "alerts": len(alerts),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,

        "precision": precision,
        "recall": recall,
        "f1": f1,

        "matching_policy": {
            "early_tolerance_s": early_tolerance,
            "late_tolerance_s": late_tolerance,
            "exit_grace_s": exit_grace
        },

        "matched_alerts_at_or_after_fight_end": sum(
            r.get("alert_after_fight_end", False)
            for r in rows
        ),

        "confirmation_delay": delay_stats([
            r["confirmation_delay_s"]
            for r in rows
            if r["result"] == "TP"
        ]),

        "termination_delay": delay_stats([
            r["termination_delay_s"]
            for r in rows
            if r.get("termination_delay_s") is not None
        ]),

        "prediction_records": len(predictions),
        "valid_predictions": valid,
        "unavailable_records": len(predictions) - valid
    }

    return summary, rows


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ground-truth",
        required=True
    )

    parser.add_argument(
        "--results-dir",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        default=None
    )

    parser.add_argument(
        "--early-tolerance",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--late-tolerance",
        type=float,
        default=7.0
    )

    parser.add_argument(
        "--exit-grace",
        type=float,
        default=2.0
    )

    args = parser.parse_args()

    for name in (
        "early_tolerance",
        "late_tolerance",
        "exit_grace"
    ):

        value = getattr(args, name)

        if not math.isfinite(value) or value < 0:
            parser.error(
                f"{name} must be finite and nonnegative"
            )

    results_dir = Path(args.results_dir)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else results_dir / "evaluation"
    )

    # Load evaluation data
    ground_truth = load_json(args.ground_truth)

    events = load_json(
        results_dir / "events.json"
    )

    predictions = load_jsonl(
        results_dir / "predictions.jsonl"
    )

    # Evaluate
    summary, rows = evaluate(
        ground_truth,
        events,
        predictions,
        args.early_tolerance,
        args.late_tolerance,
        args.exit_grace
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save summary
    with (output_dir / "summary.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    # Save individual event matching results
    columns = [
        "result",
        "camera_id",
        "event_id",
        "alert_id",
        "gt_start_time_s",
        "gt_end_time_s",
        "first_positive_time_s",
        "confirmed_time_s",
        "fight_prob",
        "confirmation_delay_s",
        "alert_after_fight_end",
        "deactivated_time_s",
        "termination_delay_s",
        "termination_status"
    ]

    with (output_dir / "matches.csv").open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    # Print evaluation results
    print("\n===== FIGHT EVALUATION =====\n")

    print(f"TP: {summary['true_positives']}")
    print(f"FP: {summary['false_positives']}")
    print(f"FN: {summary['false_negatives']}")

    for key in ("precision", "recall", "f1"):

        value = summary[key]

        print(
            f"{key}: {value:.2%}"
            if value is not None
            else f"{key}: N/A"
        )

    for key in (
        "confirmation_delay",
        "termination_delay"
    ):

        stats = summary[key]
        value = stats["mean_s"]

        print(
            f"{key}: {value:.3f}s "
            f"(mean, n={stats['count']})"
            if value is not None
            else f"{key}: N/A"
        )

    print(
        f"Valid prediction records: "
        f"{summary['valid_predictions']}/"
        f"{summary['prediction_records']}"
    )

    print(
        f"Matched alerts at/after fight end: "
        f"{summary['matched_alerts_at_or_after_fight_end']}"
    )

    print(f"\nSaved evaluation: {output_dir}")


if __name__ == "__main__":
    main()
