"""Recover integer counts from the archived, rounded classification reports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ratio(n, d):
    return n / d if d else 0.0


def metrics(tn, fp, fn, tp):
    return {
        "negative": (
            ratio(tn, tn + fn),
            ratio(tn, tn + fp),
            ratio(2 * tn, 2 * tn + fn + fp),
        ),
        "positive": (
            ratio(tp, tp + fp),
            ratio(tp, tp + fn),
            ratio(2 * tp, 2 * tp + fn + fp),
        ),
        "accuracy": (ratio(tn + tp, tn + tp + fp + fn),),
    }


def recover(report):
    rows = {
        parts[0]: parts[1:]
        for parts in map(str.split, report.splitlines())
        if parts and parts[0] in {"negative", "positive", "accuracy"}
    }
    n, p = (int(rows[label][-1]) for label in ("negative", "positive"))
    if n + p != int(rows["accuracy"][-1]):
        raise ValueError("Inconsistent support")
    matches = []
    for tn in range(n + 1):
        for tp in range(p + 1):
            counts = (tn, n - tn, p - tp, tp)
            if all(
                [f"{x:.2f}" for x in values] == rows[label][:-1]
                for label, values in metrics(*counts).items()
            ):
                matches.append(counts)
    if len(matches) != 1:
        raise ValueError(f"Expected one reconstruction, found {len(matches)}")
    return matches[0]


def results():
    reports = json.loads((ROOT / "reports.json").read_text())["reports"]
    counts = {item["model"]: recover(item["report"]) for item in reports}
    supports = {(tn + fp, fn + tp) for tn, fp, fn, tp in counts.values()}
    if len(supports) != 1:
        raise ValueError("Reports have different class totals")
    n, p = supports.pop()
    return {**counts, "Always negative": (n, 0, p, 0)}


if __name__ == "__main__":
    print("model | TN FP FN TP | precision recall accuracy")
    for name, counts in results().items():
        stats = metrics(*counts)
        precision, recall, _ = stats["positive"]
        print(
            name,
            "|",
            *counts,
            "|",
            f"{precision:.1%}" if counts[1] + counts[3] else "—",
            f"{recall:.1%}",
            f"{stats['accuracy'][0]:.1%}",
        )
