# How SENTINEL developed

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Problem | How do you find anomalies without labels? | No single detector family covers spikes, level shifts and odd shapes | Combine detectors from different families |
| 2. Detectors | Which families? | Robust z-score, IQR, Isolation Forest, forecast residual, level shift, matrix profile | Decide how to combine them |
| 3. Combining | Union, average or vote? | Vote of the four point detectors, two votes by default | Give the user a reliability number |
| 4. Self-check (June 2026) | How can an unlabelled upload be graded? | Inject 10 spikes with known positions, tune thresholds, report F1 | Deploy for the course submission |
| 5. Frozen-threshold benchmark (December 2026) | Does the self-grade transfer? | Yes for same-size spikes (0.944), no for small spikes (0.452) or the demo's planted anomalies (2 of 4 events) | Inject other anomaly shapes, tune and score on different seeds |

## 1. Why several detectors

After the forecasting assignment, the obvious approach was to flag points far from a forecast.
That catches spikes but not a level shift that the forecast quickly adapts to, while a level-shift test misses isolated spikes and a global z-score misses anomalies inside the normal range.
Instead of choosing, the app runs six detectors from different families and shows all of them in a heatmap, so the user can see which kind of evidence each flag rests on.

## 2. From six scores to one answer

Averaging scores lets one confident detector dominate, and a union of flags reports far too much.
A vote over the four point detectors (z-score, IQR, Isolation Forest, forecast residual) with a default of two agreeing detectors was the compromise.
The level-shift and matrix-profile detectors stayed in the display but outside the vote, because their scores rise around an event rather than at a point.

## 3. Grading without labels

A user uploading their own sensor data has no labels, so the app manufactures some: it injects ten spikes of 4 to 7 standard deviations at random positions, tunes each detector's threshold for F1 on those positions and reports the resulting F1.
This made the dashboard show a reassuring 0.889 for the consensus.

## 4. Checking the check

For this write-up I froze the thresholds after the app's tuning step and tested where they had not been tuned.
On spikes of the same size at new positions the consensus scored 0.944, so the in-app number is not an artefact of tuning on the test labels.
But the injected anomalies are the easiest kind.
With spikes of 2 to 3 standard deviations the consensus fell to 0.452, and on the anomalies that the demo generator itself plants (a level rise, a drop and two spikes) it found two of four events, missing the drop and the later spike.
The forecast residual detector, best on every spike test, flagged only the first point of the rise and of the drop, because the AR model adapts to a new level within a few points, and the global z-score flagged the end of the upward trend as anomalous.
The README's roadmap follows directly: inject the anomaly shapes the app claims to detect, and report scores on injections it did not tune on.
