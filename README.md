# SENTINEL: time-series anomaly detection in the browser

Upload a CSV, pick a numeric column, and six detectors score every point: robust z-score, IQR fence, Isolation Forest on rolling windows, forecast residual (a ridge AR(10) model), level shift and a matrix-profile discord search.
A point is confirmed as an anomaly only when enough of the four point detectors agree (two votes by default).
The app then injects synthetic spikes into the series to grade itself and shows F1, a detector heatmap and the vote distribution.

The self-grade looks strong (consensus F1 **0.889**), and it holds on new spikes of the same size (**0.944** over 30 random placements).
It does not hold on what matters more: on spikes of 2 to 3 standard deviations consensus F1 falls to **0.452**, and on the demo file's own planted anomalies the consensus finds **2 of 4** events, missing a 10-point drop and a spike.

| | |
|---|---|
| Context | Hongik University, Time Series Analysis course, assignment 2 (anomaly detection web app), June 2026 |
| My role | Everything: detectors, voting, self-evaluation, Flask app, front end, deployment |
| Live app | https://sentinel-anomaly.onrender.com (Render free plan, first load can take a minute) |
| Stack | Flask, NumPy, pandas, scikit-learn, Chart.js |

## Why this project

The course's first assignment, [TimeFlow](https://github.com/chaechae618/timeflow-v2), forecast a series.
The second asked for anomaly detection, where the hard part is not computing a score but deciding what counts as an anomaly without labels.
Every detector family has a blind spot: z-scores and IQR fences miss anomalies inside the normal range, forecast residuals miss slow drifts, level-shift tests miss spikes.
So the design question was how to combine detectors and how a user can tell whether the result is trustworthy when there is no ground truth.

## Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Six detectors from different families | One strong model | Each family misses a different anomaly shape; disagreement is information |
| Consensus vote over the four point detectors (default 2) | Union of all flags | A union flags too much; a vote suppresses single-detector noise |
| Self-evaluation by injecting spikes with known positions | Report flags only | Without labels the user has no idea how reliable the flags are |
| Per-detector threshold chosen on the injected series (precision at least 0.6, floor 0.5) | One fixed threshold | Detector scores have different distributions |
| Scores normalised to 0 to 1 by the series maximum | Raw scores | Lets one threshold scale and one heatmap cover all detectors |
| One variable analysed at a time | Joint multivariate model | Simple and explainable for a course deadline. The earlier README called the app multivariate; it is not |

## How it works

```mermaid
flowchart LR
    A[CSV upload] --> B[Detect time column,<br/>pick numeric variable]
    B --> C1[Robust z-score]
    B --> C2[IQR fence]
    B --> C3[Isolation Forest]
    B --> C4[Forecast residual]
    B --> C5[Level shift]
    B --> C6[Matrix profile]
    B --> D[Inject 10 spikes<br/>4 to 7 sd, seed 42]
    D --> E[Tune each threshold<br/>on the injected labels]
    E --> F[Vote of the four<br/>point detectors]
    C1 & C2 & C3 & C4 --> F
    F --> G[Anomalies, F1,<br/>heatmap, vote histogram]
    C5 & C6 --> G
```

## Installation and usage

    pip install -r requirements.txt
    python app.py                     # http://localhost:5000, the demo CSV is built in
    python eval/injection_benchmark.py

## Evaluation

### What the app reports, and why it is an upper bound

`/analyze` injects ten spikes of 4 to 7 standard deviations with a fixed seed, picks each detector's threshold to maximise F1 on those injected labels, and reports F1 on the same labels.
Choosing the threshold and scoring it on one set of answers can only overstate the result.
It also reports a point-adjusted F1, which credits a whole anomaly window when any point in it is flagged; every injected anomaly is a single point, so this number always equals the plain F1.

### Freezing the thresholds and testing elsewhere

`eval/injection_benchmark.py` repeats the app's tuning step on the built-in demo series, freezes the thresholds and tests three things the tuning never saw: spikes of the same size at 30 new random positions, smaller spikes, and the anomalies that the demo generator itself plants (a level rise over rows 100 to 114, a spike at 220, a drop over 350 to 359, a spike at 420).
Event recall counts an event as found when any of its points is flagged.

| Detector | In-app F1 | New spikes 4 to 7 sd | 3 to 4 sd | 2 to 3 sd | Demo anomalies F1 | Events found |
|---|---|---|---|---|---|---|
| Robust z-score | 0.889 | 0.910 | 0.532 | 0.379 | 0.571 | 2/4 |
| IQR fence | 0.571 | 0.757 | 0.527 | 0.301 | 0.615 | 1/4 |
| Isolation Forest | 0.762 | 0.680 | 0.401 | 0.247 | 0.612 | 1/4 |
| Forecast residual | 0.947 | 0.973 | 0.838 | 0.744 | 0.187 | 3/4 |
| **Consensus, 2 votes** | **0.889** | **0.944** | **0.649** | **0.452** | **0.727** | **2/4** |

What this shows:

- For spikes as large as the ones it injects, the app's self-grade is honest: new positions score as well as the tuned ones.
- It says little about smaller anomalies. At 2 to 3 standard deviations, closer to what a real sensor fault looks like, consensus F1 halves.
- The forecast residual detector is the best spike detector by far, and it touches 3 of the 4 demo events, but it flags only the first point of the rise and of the drop: once a level change starts, the AR model follows it, so its point F1 is 0.187.
- The consensus catches the 15-point rise and the spike at row 220 but misses the drop (rows 350 to 359) and the spike at 420. Robust z-score also flags rows 440 to 448 that are not anomalies: the demo has an upward trend, and a global median ranks the latest normal points as extreme.
- The self-check only injects spikes, so the level-shift and matrix-profile detectors, built for the other anomaly shapes, are never graded and are not in the vote.
- Three of four tuned thresholds sit exactly on the 0.5 floor, so the tuning mostly returns its floor rather than a learned value.

### Limitations

- One synthetic demo series; real labelled benchmarks (for example the Numenta Anomaly Benchmark) are the next step.
- Scores are divided by the series maximum, so a single huge spike shrinks every other point's score and can hide smaller anomalies.

## What came next

1. Inject level shifts and drifts as well as spikes, so the self-check grades every detector the app shows.
2. Tune on one injection seed and report on others, as the benchmark does, so the number shown is not an upper bound.
3. Add the level-shift detector to the vote with its own weight, since the point detectors disagree exactly on sustained events.
4. Evaluate on a labelled public benchmark and analyse several columns jointly, which the original README promised.

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | Detectors, injection, threshold tuning, voting, Flask routes |
| `templates/index.html` | Single-page dashboard |
| `render.yaml`, `Procfile` | Render deployment |
| `eval/injection_benchmark.py` | Frozen-threshold benchmark and its result file |
| `docs/JOURNEY.md` | How the design developed |

## What I learned

A self-evaluation is only as good as the anomalies it imagines: injecting large spikes produced a reassuring number that hid the two failures a user would care about, small faults and sustained shifts.
Detectors that disagree are more useful as a diagnosis ("the residual detector saw a spike, the z-score saw a level change") than as votes to be counted.
