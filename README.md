<div align="center">

# 🛰️ Sentinel

### Six anomaly detectors vote, and the app grades itself by planting anomalies it knows the answer to

<img src="https://img.shields.io/badge/Flask-app-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask app"> <img src="https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn Isolation Forest"> <img src="https://img.shields.io/badge/Detectors-6%20families-7C3AED?style=for-the-badge" alt="Detectors 6 families"> <img src="https://img.shields.io/badge/Render-live-46E3B7?style=for-the-badge&logo=render&logoColor=white" alt="Render live">

[Live app](https://sentinel-anomaly.onrender.com) &nbsp;|&nbsp; [Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| Without labels, a user cannot tell whether an anomaly detector's flags mean anything | Six detectors from different families, a vote over the four point detectors, and self-evaluation by injecting 10 known spikes | Consensus F1 **0.889** on its own injected spikes, **0.944** on fresh 4 to 7 sd spikes<br>Drops to **0.452** for subtle 2 to 3 sd spikes<br>Demo file: **2 of 4** planted events caught |

| | |
|---|---|
| Context | Hongik University, Time Series Analysis course, assignment 2 (anomaly detection web app), June 2026 |
| My role | Everything: detectors, voting, self-evaluation, Flask app, front end, deployment |
| Live app | https://sentinel-anomaly.onrender.com (Render free plan, first load can take a minute) |
| Stack | Flask, NumPy, pandas, scikit-learn, Chart.js |

## 📌 Overview

Upload a CSV, pick a numeric column, and six detectors score every point: robust z-score, IQR fence, Isolation Forest on rolling windows, forecast residual (a ridge AR(10) model), level shift and a matrix-profile discord search.
A point is confirmed as an anomaly only when enough of the four point detectors agree (two votes by default).
The app then injects synthetic spikes into the series to grade itself and shows F1, a detector heatmap and the vote distribution.

The self-grade looks strong (consensus F1 **0.889**), and it holds on new spikes of the same size (**0.944** over 30 random placements).
It does not hold on what matters more: on spikes of 2 to 3 standard deviations consensus F1 falls to **0.452**, and on the demo file's own planted anomalies the consensus finds **2 of 4** events, missing a 10-point drop and a spike.

## 💡 Why this exists

> 🔦 *Every detector has a blind spot. A z-score misses an anomaly inside the normal range, a forecast residual misses a slow drift, a level-shift test misses a spike.*

The first course assignment forecast a series ([TimeFlow](https://github.com/chaechae618/timeflow-v2)). The second asked for anomaly detection, where computing a score is easy and deciding what counts as an anomaly, with no labels, is the hard part.

Two design questions followed: how to combine detectors so their blind spots cover each other, and **how a user can tell whether the result is trustworthy when there is no ground truth**.

**The answer I tried:** plant anomalies whose positions are known, tune on them, and report how well the app finds them.

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    U(["📄 CSV upload"]):::input --> V["🔢 Pick time column<br/>and variable"]:::rule
    V --> D1["📐 Robust z-score"]:::ai
    V --> D2["📦 IQR fence"]:::ai
    V --> D3["🌲 Isolation Forest"]:::ai
    V --> D4["🔮 Forecast residual"]:::ai
    V --> D5["🪜 Level shift"]:::ai
    V --> D6["🧬 Matrix profile"]:::ai
    V --> INJ["💉 Inject 10 spikes<br/>known positions"]:::warn
    INJ --> TN["🎚️ Tune each threshold"]:::rule
    TN --> VOTE{"🗳️ Vote of 4<br/>point detectors"}:::rule
    D1 & D2 & D3 & D4 --> VOTE
    VOTE --> OUT["🚨 Anomalies, F1,<br/>heatmap"]:::out
    D5 & D6 --> OUT
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Six detectors from different families | One strong model | Each family misses a different anomaly shape; disagreement is information |
| Consensus vote over the four point detectors (default 2) | Union of all flags | A union flags too much; a vote suppresses single-detector noise |
| Self-evaluation by injecting spikes with known positions | Report flags only | Without labels the user has no idea how reliable the flags are |
| Per-detector threshold chosen on the injected series (precision at least 0.6, floor 0.5) | One fixed threshold | Detector scores have different distributions |
| Scores normalised to 0 to 1 by the series maximum | Raw scores | Lets one threshold scale and one heatmap cover all detectors |
| One variable analysed at a time | Joint multivariate model | Simple and explainable for a course deadline. The earlier README called the app multivariate; it is not |

## 🚀 Quick start

    pip install -r requirements.txt
    python app.py                     # http://localhost:5000, the demo CSV is built in
    python eval/injection_benchmark.py

## 📊 Evaluation

> [!IMPORTANT]
> The self-score (F1 **0.889**) holds on fresh spikes of the same size (**0.944**) but falls to **0.649** at 3 to 4 sd and **0.452** at 2 to 3 sd. On the demo file's own planted anomalies the vote catches **2 of 4** events.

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

## 🔭 What came next

1. Inject level shifts and drifts as well as spikes, so the self-check grades every detector the app shows.
2. Tune on one injection seed and report on others, as the benchmark does, so the number shown is not an upper bound.
3. Add the level-shift detector to the vote with its own weight, since the point detectors disagree exactly on sustained events.
4. Evaluate on a labelled public benchmark and analyse several columns jointly, which the original README promised.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `app.py` | Detectors, injection, threshold tuning, voting, Flask routes |
| `templates/index.html` | Single-page dashboard |
| `render.yaml`, `Procfile` | Render deployment |
| `eval/injection_benchmark.py` | Frozen-threshold benchmark and its result file |
| `docs/JOURNEY.md` | How the design developed |

## 🧠 What I learned

A self-evaluation is only as good as the anomalies it imagines: injecting large spikes produced a reassuring number that hid the two failures a user would care about, small faults and sustained shifts.
Detectors that disagree are more useful as a diagnosis ("the residual detector saw a spike, the z-score saw a level change") than as votes to be counted.
