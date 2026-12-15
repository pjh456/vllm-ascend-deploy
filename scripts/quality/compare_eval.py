#!/usr/bin/env python3
"""Compare two evalscope accuracy runs sample-by-sample.

Primary use: PD router (system under test) vs decode-only (no PD transfer).
Greedy decoding should make the two runs agree; differing samples point at a
data-path problem (KV transfer, block mapping, prefix cache) rather than a
model-quality difference.

Usage:
  python3 compare_eval.py <runA> <runB> [--max-show 5]

<runA>/<runB> are evalscope work dirs containing predictions/qwen4/*.jsonl
and reports/qwen4/*.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PREFERRED = ("gsm8k", "math_500", "mmlu", "cmmlu", "arc", "hellaswag", "ifeval")


def load_predictions(root: Path) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(root.glob("predictions/*/*.jsonl")):
        dataset = path.stem
        for line in path.open(encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            idx = str(row.get("index"))
            out[dataset][idx] = row
    return out


def content_of(row: dict) -> str:
    mo = row.get("model_output")
    if not isinstance(mo, dict):
        return ""
    choices = mo.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return msg.get("content") or choices[0].get("text") or ""


def prompt_of(row: dict) -> str:
    msgs = row.get("messages")
    if isinstance(msgs, list):
        return json.dumps(msgs, sort_keys=True, ensure_ascii=False)
    return ""


def load_scores(root: Path) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    for path in root.glob("reports/*/*.json"):
        try:
            rep = json.loads(path.read_text())
        except Exception:
            continue
        name = path.stem
        metrics = rep.get("metrics")
        if isinstance(metrics, dict):
            items = metrics.items()
        elif isinstance(metrics, list):
            items = []
            for item in metrics:
                if not isinstance(item, dict):
                    continue
                identity = item.get("identity") or {}
                label = identity.get("name") or item.get("name") or "metric"
                items.append((label, item.get("score")))
        else:
            items = []
        for metric, value in items:
            if isinstance(value, (int, float)):
                scores[name][str(metric)] = float(value)
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--max-show", type=int, default=3)
    ap.add_argument(
        "--min-agreement",
        type=float,
        default=97.0,
        help="fail below this sample-level agreement (%%); greedy vLLM still "
        "flips a few tokens when batch composition changes",
    )
    args = ap.parse_args()

    preds_a = load_predictions(args.run_a)
    preds_b = load_predictions(args.run_b)
    scores_a = load_scores(args.run_a)
    scores_b = load_scores(args.run_b)

    datasets = sorted(set(preds_a) & set(preds_b))
    if not datasets:
        print("no common prediction files; check run dirs", file=sys.stderr)
        return 2

    total = same = prompt_mismatch = 0
    per_ds: dict[str, tuple[int, int, int, int]] = {}
    worst: list[tuple[float, str, str, str, str]] = []

    for ds in datasets:
        a, b = preds_a[ds], preds_b[ds]
        common = sorted(set(a) & set(b), key=lambda x: int(x) if x.isdigit() else x)
        ds_total = ds_same = ds_pm = ds_score_same = 0
        for idx in common:
            ds_total += 1
            total += 1
            ta, tb = content_of(a[idx]), content_of(b[idx])
            if prompt_of(a[idx]) != prompt_of(b[idx]):
                prompt_mismatch += 1
                ds_pm += 1
            if ta.strip() == tb.strip():
                same += 1
                ds_same += 1
                ds_score_same += 1
            elif len(worst) < 50:
                worst.append((0.0, ds, idx, ta[:160], tb[:160]))
        per_ds[ds] = (ds_total, ds_same, ds_pm, ds_score_same)

    print(f"A = {args.run_a}")
    print(f"B = {args.run_b}\n")
    print(f"{'dataset':34} {'n':>6} {'same':>7} {'rate':>7} {'prompt_diff':>11}")
    print("-" * 72)
    for ds in datasets:
        n, s, pm, _ = per_ds[ds]
        rate = 100.0 * s / n if n else 0.0
        print(f"{ds:34} {n:6d} {s:7d} {rate:6.2f}% {pm:11d}")
    print("-" * 72)
    rate = 100.0 * same / total if total else 0.0
    print(f"{'TOTAL':34} {total:6d} {same:7d} {rate:6.2f}% {prompt_mismatch:11d}")

    if scores_a or scores_b:
        print("\nreported scores (A vs B):")
        for ds in sorted(set(scores_a) | set(scores_b)):
            keys = sorted(set(scores_a.get(ds, {})) | set(scores_b.get(ds, {})))
            for k in keys:
                va = scores_a.get(ds, {}).get(k)
                vb = scores_b.get(ds, {}).get(k)
                if va is not None or vb is not None:
                    print(f"  {ds:30} {k:10} A={va} B={vb}")

    if worst:
        print(f"\nfirst {min(len(worst), 10)} differing samples:")
        for _, ds, idx, ta, tb in worst[: 10]:
            print(f"\n[{ds}] index={idx}")
            print(f"  A: {ta!r}")
            print(f"  B: {tb!r}")

    # Two identical PD runs already differ by ~1.5-2 pp on 200-500 samples
    # (batch-composition numerics), so use a loose sample-level bar and read
    # the reported score deltas together with the diff samples.
    return 0 if rate >= args.min_agreement else 1


if __name__ == "__main__":
    raise SystemExit(main())
