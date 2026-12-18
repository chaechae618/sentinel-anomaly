"""How much of SENTINEL's self-evaluation survives on data it did not tune on?

The app (see /analyze in app.py) injects 10 spikes of 4 to 7 standard
deviations into the uploaded series with a fixed seed, picks each detector's
threshold to maximise F1 on those same injected labels, and then reports F1
on those same labels. Threshold choice and scoring use one set of answers,
so the reported F1 is an upper bound.

This script reruns that procedure on the built-in demo series and then asks
three questions with the thresholds frozen:

1. New injections: the same kind of spikes at other random positions
   (30 seeds). Same difficulty, unseen positions.
2. Smaller spikes: 2 to 3 and 3 to 4 standard deviations.
3. The demo's own anomalies: make_demo_csv() plants a level rise
   (rows 100 to 114), a spike (220), a drop (350 to 359) and a spike (420).
   These are real labels the thresholds never saw. Event recall counts an
   event as found if any of its points is flagged.

Consensus uses the app's default of 2 votes over the four point detectors.

    pip install -r requirements.txt
    python eval/injection_benchmark.py
"""
from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as sentinel  # noqa: E402

DETS = sentinel.POINT_DETECTORS
N_VOTES = 2
EVENTS = [(100, 115), (220, 221), (350, 360), (420, 421)]


def inject(series, seed, lo, hi):
    rng = np.random.default_rng(seed)
    n, std = len(series), series.std()
    out, labels = series.copy(), np.zeros(n, dtype=int)
    for idx in rng.choice(np.arange(10, n - 10), size=10, replace=False):
        out[idx] += rng.choice([-1, 1]) * std * rng.uniform(lo, hi)
        labels[idx] = 1
    return out, labels


def predictions(series, thresholds):
    preds = {d: (sentinel.DETECTORS[d](series) >= thresholds[d]).astype(int) for d in DETS}
    votes = sum(preds.values())
    preds["Consensus (2 votes)"] = (votes >= N_VOTES).astype(int)
    return preds


def f1(preds, labels):
    return sentinel.compute_f1(preds, labels)[2]


def main() -> None:
    demo = pd.read_csv(StringIO(sentinel.make_demo_csv()))
    base = demo["temp_sensor"].to_numpy(dtype=float)
    truth = np.zeros(len(base), dtype=int)
    for s, e in EVENTS:
        truth[s:e] = 1

    # the app's own procedure: tune on seed 42, score on seed 42
    inj, lab = sentinel.inject_anomalies(base)
    thresholds = {d: max(0.5, sentinel.auto_threshold(sentinel.DETECTORS[d](inj), lab)) for d in DETS}
    in_app = {k: f1(p, lab) for k, p in predictions(inj, thresholds).items()}

    def mean_f1(lo, hi, seeds=range(30)):
        acc = {k: [] for k in in_app}
        for seed in seeds:
            x, y = inject(base, seed, lo, hi)
            for k, p in predictions(x, thresholds).items():
                acc[k].append(f1(p, y))
        return {k: float(np.mean(v)) for k, v in acc.items()}

    new_same = mean_f1(4, 7)
    new_3_4 = mean_f1(3, 4)
    new_2_3 = mean_f1(2, 3)
    real = predictions(base, thresholds)

    rows = []
    for k in in_app:
        p = real[k]
        found = sum(bool(p[s:e].any()) for s, e in EVENTS)
        rows.append((k, in_app[k], new_same[k], new_3_4[k], new_2_3[k], f1(p, truth), f"{found}/4", int(p.sum())))
    head = ("detector", "in-app F1", "new 4-7sd", "new 3-4sd", "new 2-3sd", "demo F1", "events", "flags")
    lines = ["SENTINEL detectors with thresholds frozen after the app's own tuning step",
             "thresholds: " + ", ".join(f"{d} {t:.2f}" for d, t in thresholds.items()), "",
             f"{head[0]:<22}" + "".join(f"{h:>11}" for h in head[1:])]
    for r in rows:
        lines.append(f"{r[0]:<22}" + "".join(f"{v:>11.3f}" for v in r[1:6]) + f"{r[6]:>11}{r[7]:>11}")
    lines += ["", f"demo series: {len(base)} points, {truth.sum()} anomalous in 4 events"]
    text = "\n".join(lines)
    print(text)
    (ROOT / "eval" / "injection_benchmark_result.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
