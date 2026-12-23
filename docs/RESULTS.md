# Results

## Overview

**On CARLA renders, 8 of 10 tracked outputs of openpilot v0.9.7's `supercombo` go nearly constant. Its uncertainty rises, but a limit set on one real recording does not carry over to the other.**

`supercombo` is the end-to-end neural network that drives [openpilot](https://github.com/commaai/openpilot),
the L2 driver-assistance system deployed on comma hardware on public roads. This project instruments
openpilot's shipped `supercombo` model and asks one question:

> Shown rendered input, do the model's own exported signals show that something is wrong?

**For the exported uncertainty, the answer depends on the real recording it is compared with.** On
CARLA-rendered driving scenes, openpilot v0.9.7's outputs go near-constant
across 8 of its 10 tracked output readouts, its internal recurrent state contracts to a single point, and its
exported predictive-uncertainty heads rise 1.20 to 1.84x against both real recordings pooled (against the RAM alone,
lead uncertainty is 0.90x). Against both real recordings pooled (Subaru and RAM),
all 219 CARLA frames stay below the 95th percentile on all three channels. Against the Subaru alone, plan and lead
uncertainty exceed that car's maximum on all 219 frames. A limit taken from the Subaru would also flag nearly every
real RAM frame, so it does not single out CARLA. An internal recurrent signal encodes the collapse as well, and its
calibration carries over better between recordings (E6). A monitor on output activity was not tested.

The dashcam image is shifted toward simulator until the predicted path stops changing; the model's own uncertainty rises but stays within the range of the pooled real recordings ([how that depends on the comparison](#the-uncertainty-result-depends-on-the-comparison)). Two real night and glare recordings do not collapse it. An earlier demo video showed a "model confidence" percentage. The model has no such output: the demo script computed it from the plan uncertainty with a hand-chosen scale, so the video is no longer linked.

Detailed findings and per-experiment write-ups, moved from the front page README. Per-experiment tables are in `report/`.

## Findings

![The four findings at a glance](../report/figures/hero.png)

The study rests on a **parity-controlled** reimplementation of openpilot v0.9.7 `supercombo` inference,
agreeing with comma's own reference output on real footage to **100% of 1159 frames within
±0.5 m/s²** (median absolute deviation 0.04 m/s²). With this control established, the negative result
below is attributable to the model rather than to the harness. The model was then evaluated on real
comma footage against CARLA renders, with every output head, every predicted uncertainty, and the
internal feature vector instrumented.

| | Experiment | Result |
|---|---|---|
| **E1** | output collapse | 8 / 10 tracked output readouts (7 heads + 3 scalars derived from them: plan, lane lines, road edges, lead, curvature, ...) fall to **< 1%** of their real-footage temporal activity on simulated input |
| **E2** | latent-space OOD | the 512-D recurrent feature vector contracts to **0.00001×** the real spread: 219 distinct simulated frames map onto a single point |
| **E3** | uncertainty depends on the reference | outputs shed **~99.5%** of their activity while predicted uncertainty rises 1.2-1.8× against both cars pooled. **0%** of simulated frames exceed the 95th percentile of both cars pooled; against the Subaru alone, plan and lead uncertainty exceed that car's maximum on **100%** |
| **E4** | discontinuous onset | under a real-to-CARLA blend, output activity first inflates to **6.3×** baseline (ghosted-input thrash), then collapses across a **hard discontinuity** at ~78% CARLA (transition width **0.015**); plan uncertainty rises early in the blend (0.33 to 0.59 by alpha 0.40) and barely changes at the discontinuity (0.56 to 0.55) |
| **E5** | encoder stays active | per-stage temporal activity (CARLA / real) holds at or above baseline through the full sweep (minimum 0.96; several stages amplify 1.4-2.1×). Activity magnitude is not proof of correct perception, but it rules out an encoder that has gone quiescent: the earliest contraction among probed tensors is **downstream** of the encoder, in the recurrent / policy stack |
| **E6** | internal detectability | a 1st-percentile threshold on the rolling spread of the model's own 512-D recurrent vector fires on >50% of CARLA-blended frames at alpha 0.550, well ahead of the E4 discontinuity at ~0.78. Leave-one-corpus-out across four real corpora yields a **2.41%** mean false-positive rate (95% CI [0%, 5.17%]) |
| **E7** | bounded coverage | over 15 ImageNet-C corruptions × 5 severities, E6 (a collapse detector) largely misses photometric corruption (mean AUROC 0.52-0.74); feature-space baselines (Mahalanobis) recover what E6 cannot |

Every public claim and its boundary is registered in [`evidence_register.md`](evidence_register.md).


## Significance

Driving models are often tested in simulation. If a model reacts to the simulator as v0.9.7 reacts to
CARLA, stable and plausible outputs can come from a model that has **collapsed onto a near-constant
output** rather than from one that follows the scene. The exported uncertainty does not settle the
matter here: whether it flags the collapse depends on the car that sets the limit (E3). A monitor on the
recurrent state is one way to detect it (E6). A monitor on output activity might work too and was not
tested. No closed-loop or pass/fail test was run.

This is consistent with comma's own experience: openpilot's official simulator bridge (MetaDrive) is
[reported to drive erratically](https://github.com/commaai/openpilot/issues/31711), and comma
employs simulation for integration and CI testing rather than for trusting model behavior.

**Provenance.** The project began as an attempt to reproduce a documented openpilot failure,
[phantom braking at highway overpass shadows](https://github.com/commaai/openpilot/issues/20704),
inside CARLA. The reproduction harness was built and functions (`src/scenario.py`), but the model
did not respond to the simulated scenes. Investigating that non-response produced the teardown above,
and the project pivoted from reproducing a known bug to rigorously characterizing this output collapse. The phantom-braking harness was retained as the control that exposed the result.

## Controls and validity

- **Parity control.** `src/run_parity.py` reproduces comma's v0.9.7 reference output on a real
  segment to 100% within ±0.5 m/s², foreclosing the first objection any reviewer would raise, that
  the reimplementation is itself at fault, before a single claim is made.
- **Responsiveness on real data.** Every output head exhibits substantial frame-to-frame activity on
  real footage (E1, "real activity" column); the collapse is specific to simulation.
- **Two real segments, two vehicles** (Subaru highway, RAM), each initialized from an independent
  recurrent state with the warmup transient discarded, so the real baseline is neither a single
  recording nor contaminated by initialization.
- **Reported null result on the original objective.** `src/scout_phantom.py` scanned v0.9.7's output
  on real drives for phantom brakes and found legitimate curve and intersection braking but **no
  confirmed phantom brake** in the sample. Phantom braking is rare and the readily accessible data is
  failure-poor: a substantive finding about the difficulty of the original problem, reported rather
  than suppressed.


## Experiments

<details>
<summary><b>E1: Output collapse map</b></summary>

For each output head, the temporal activity (mean per-element standard deviation across frames) on
CARLA versus real footage. 8 of 10 heads fall below 1% of real activity, including every perception
head (`lane_lines`, `road_edges`, `lead`) and every planning head (`plan`, `accel`, `desired_curv`,
`desire_state`). `pose` (ego-motion) partially survives at 18%, plausibly because it is driven by
frame-to-frame optical flow, which retains some signal even in simulation. `meta` (disengage and
blinker probabilities) is low-activity on real footage as well.

Full table: [`report/teardown_results.md`](../report/teardown_results.md).
</details>

<details>
<summary><b>E2: Out-of-distribution inside the model</b></summary>

![E2 feature space](../report/figures/e2_feature_ood.png)

`supercombo` carries a 512-D `hidden_state` feature vector. Projected to two dimensions (PCA fit on
real features), real driving disperses across the feature space while **219 distinct CARLA frames
contract to a single point** (feature spread 0.00001× of real). The model's internal representation
of the simulated world is frozen and degenerate.
</details>

<details>
<summary><b>E3: What the uncertainty does</b></summary>

![E3 output activity lost and uncertainty against the pooled p95](../report/figures/e3_confidence.png)

`supercombo`'s plan, lead, and curvature heads emit predicted uncertainties (MDN standard
deviations). On CARLA the outputs shed ~99.5% of their activity and predicted uncertainty rises 1.2-1.8×
against both cars pooled.
**Against Subaru and RAM pooled, not one of 219 CARLA frames exceeds the 95th percentile. Against the
Subaru alone, plan and lead uncertainty exceed that car's maximum on all 219**; curvature uncertainty
exceeds the Subaru's 95th percentile on none and the RAM's on 91. A limit from the Subaru also flags
218 (plan) and 219 (lead) of 219 real RAM frames, and a limit from the RAM flags no CARLA frame on
those two channels. So the channels do carry information, but no limit taken from one car separated
CARLA from the other car's real driving. The [table by car](#the-uncertainty-result-depends-on-the-comparison)
has all counts.
</details>

<details>
<summary><b>E4: Discontinuous onset</b></summary>

![E4 interpolation](../report/figures/e4_interpolation.png)

E1-E3 establish that the model collapses on CARLA; E4 characterizes *how the collapse arrives*. Each
real Subaru model-frame is blended with a CARLA frame, `X(alpha) = (1-alpha)·real + alpha·CARLA`,
swept across 29 auto-refined alpha points. Across the first ~78% of the blend the model never
degrades gracefully: output activity instead *inflates*, peaking at **6.3× baseline** near alpha 0.42
as the ghosted double-exposure drives erratic, high-variance output. Then, within a **0.015-wide
window near alpha 0.79**, activity falls across a discontinuity from 1.4× to 0.03× of real. The
512-D recurrent vector, by contrast, migrates smoothly to the CARLA centroid and saturates by alpha
0.47, so the internal representation collapses well before the outputs do. Plan uncertainty
rises early, from 0.33 to 0.59 by alpha 0.40, then stays between 0.53 and 0.59 and barely changes at the
discontinuity (0.562 to 0.553). From alpha 0.725 on, every frame lies above the 95th percentile of the Subaru source.

The blend superimposes two scenes, so intermediate frames are a double-exposure rather than a
content-preserving morph: E4 is an overlay-interference probe along a monotone real-to-sim axis.
Full table: [`report/e4_results.md`](../report/e4_results.md).
</details>

<details>
<summary><b>E5: Is the collapse in the encoder, or downstream of it?</b></summary>

![E5 layer localization](../report/figures/e5_layer_localization.png)

Exposing one intermediate tensor per vision-encoder stage (stem, stages.0-3, post-pool flatten) in
the ONNX graph and re-running the E4 sweep contradicts the naive hypothesis: across all six encoder
layers, temporal activity on CARLA holds at or above baseline, and several stages amplify (stage3
2.06×, head 2.14×). No encoder stage collapses. Absolute mean magnitudes *do* shift (stem 1.24×, head
1.33×), so the encoder produces differently-distributed but fully temporally-active features. The
collapse in E1/E2 is therefore not the encoder going quiet: among the probed tensors, the first contraction
is in the recurrent / policy stack, which turns the encoder's varying features into a near-constant hidden
state. Activity does not show that the encoder perceives the scene correctly.

Full table: [`report/e5_results.md`](../report/e5_results.md).
</details>

<details>
<summary><b>E6: Could a downstream monitor have caught this?</b></summary>

![E6 detector](../report/figures/e6_detector.png)

Rather than trust any output head, observe the rolling spread of `supercombo`'s own 512-D recurrent
vector. Calibrating the fire threshold at the 1st percentile of the rolling spread on real driving
and evaluating by leave-one-corpus-out across four real corpora (subaru, ram, ev6_night,
bronco_night) yields a **2.41% mean held-out FPR** (segment-level bootstrap 95% CI [0%, 5.17%], 6.90%
maximum on the ram fold). The initial two-corpus estimate of 1.03% was optimistic; the corpora carry
materially different rolling-spread distributions (subaru median 0.12 vs ram median 0.19), which is
precisely why the generalization gap matters. On the E4 sweep the detector fires on >50% of frames at
alpha 0.550, whereas the output-collapse discontinuity does not arrive until ~0.78: a lightweight
external monitor observing internal state can flag the shift before the outputs freeze on this Subaru
blend. On the RAM blend it gives no lead (below).

Full table: [`report/e6_results.md`](../report/e6_results.md) and [`report/corpus_scaling_results.md`](../report/corpus_scaling_results.md).
</details>

<details>
<summary><b>E4-RAM: Vehicle invariance</b></summary>

![E4-RAM interpolation](../report/figures/e4_ram_interpolation.png)

Re-running the E4 sweep with a RAM real-driving source: the collapse endpoint is identical (activity
< 1% at alpha 1.0, the feature vector freezes the same way), but the *path* differs.

| Source | Transition width | E6 fires-at-alpha | E6 headroom | Verdict |
|---|---|---|---|---|
| Subaru | 0.015 | 0.550 | 0.234 | discontinuity |
| RAM | 0.274 | 0.850 | -0.184 | gradient |

E6 fires considerably later on RAM, affording no early warning. The discontinuity-versus-gradient
distinction is segment-dependent, so E6's headroom cannot be assumed to generalize across
real-driving sources without re-calibration. Full table: [`report/e4_ram_results.md`](../report/e4_ram_results.md).
</details>

<details>
<summary><b>E7: ImageNet-C corruption sweep</b></summary>

![E7 severity sweep](../report/figures/e7_severity_sweep.png)
![E7 AUROC heatmap](../report/figures/e7_auroc_heatmap.png)

The 15 Hendrycks & Dietterich (ICLR 2019) ImageNet-C corruptions at 5 severities, applied to real
comma frames. E6 largely fails on photometric corruptions (mean AUROC 0.52-0.74), catching only
extreme corruptions that genuinely freeze the recurrent state (frost severity 5: AUROC 1.000; impulse
noise severity 5: 0.906). Feature-space baselines (Mahalanobis, Relative Mahalanobis) fire on many
corruptions, but they also produce 100% leave-one-corpus-out false-positive rates on held-out real
driving and therefore do not constitute calibrated detection. E6 monitors the temporal
dynamics of the recurrent state and fires when it freezes; photometric corruptions still yield
temporally varying sequences. A production system would therefore require both a temporal monitor
(E6) and additional detectors that demonstrate cross-corpus calibration.

Full table: [`report/e7_results.md`](../report/e7_results.md).
</details>

<details>
<summary><b>Hyperparameter ablations</b></summary>

- **KNN k**: AUROC = 1.000 for all k in {5, 10, 20, 50, 100}; the detector is insensitive to the
  neighbour count.
- **E6 window size**: AUROC ranges from 0.957 (window=10) to 1.000 (window=50); the default
  window=30 (AUROC 0.996) best balances detection power against early warning (fires-at-alpha 0.550).

Full table: [`report/ablations_results.md`](../report/ablations_results.md).
</details>


## Generalization and deployment

Four additions probe how far the finding travels and expose where the monitor fails. Their scoped
claims and source artifacts are registered in [`evidence_register.md`](evidence_register.md).

- **Second model (openpilot v0.9.6).** The full teardown was re-run on the immediately preceding
  shipped version. Parity holds (100% within ±0.5 m/s² against comma's v0.9.6 reference, n=560), but
  the failure mode differs: only 1 of 10 heads collapses, the sweep is a gradient of chaotic
  amplification (peaking at 14.6× real, holding at 3.3× at full CARLA), and the v0.9.7-calibrated
  monitor does not transfer (33% LOCO FPR). Adjacent shipped versions fail OOD in qualitatively
  distinct ways. ([v0.9.6 teardown](../report/teardown_v096_results.md), [E4](../report/e4_v096_results.md), [E6](../report/e6_v096_results.md), [parity](../report/parity_v096_results.md))
- **Real adverse weather.** Real comma-3 night footage with headlight and tail-light glare at matched
  intrinsics does **not** collapse v0.9.7 in the two recordings tested (0/10 heads, E6 fires 0%, against
  CARLA's 8/10 and 100%). Two clips do not show how common the collapse is on real roads (one
  daytime segment is the open exception noted under Limitations in [VALIDATION.md](VALIDATION.md)). ([real_weather_results.md](../report/real_weather_results.md))
- **Conformal baseline and lead time.** A split-conformal detector on the KNN-50 score matches KNN on
  single-corpus AUROC (1.000) but likewise fails the original two-corpus calibration (100% LOCO FPR).
  E6 has positive detection lead on the Subaru overlay (+0.234 blend-units) but not on RAM, so high
  AUROC and one-source lead do not imply transferable early warning. ([conformal](../report/conformal_results.md), [lead time](../report/lead_time_results.md), [RAM sweep](../report/e4_ram_results.md))
- **Deployable monitor.** E6 is a single O(d) statistic per frame. A portable C++17 implementation
  agrees with the Python reference to 3.4e-13 and runs in ~0.4 µs per frame on x86 (0.0008% of a
  20 Hz control budget). The in-the-loop ROS 2 node resides in `policy-health-monitor`; Jetson Orin
  NX on-device timing is on the [Roadmap](DEVELOPMENT.md#roadmap). ([deployment](../report/deployment_results.md), [`deploy/cpp/`](../deploy/cpp/))

## Result table, formerly on the front page

2.41% is the mean held-out false-positive rate over four real driving corpora, leave-one-corpus-out (95% CI 0 to 5.17%, worst fold 6.90%).

| Measure | Value |
|---|---|
| Output readouts collapsing below 1% of real activity (CARLA) | 8/10 |
| Recurrent-state spread vs real (CARLA) | 0.00001x |
| CARLA frames above real-driving uncertainty p95, Subaru and RAM pooled | 0/219 |
| Collapse onset blend and transition width (one source vehicle) | 0.78, 0.015 |
| Blend where monitor fires on >50% of frames (one source vehicle) | 0.55 |
| Monitor false-positive rate on v0.9.6 | 33% |

## The uncertainty result depends on the comparison

The same 219 CARLA frames against each real recording, openpilot v0.9.7. "Above" counts CARLA frames; the last column counts the other car's real frames above the same limit.

| Uncertainty | Real reference | 95th percentile | Maximum | CARLA mean | Above 95th percentile | Above maximum | Other car above 95th percentile |
|---|---|---|---|---|---|---|---|
| plan | both cars pooled | 0.635 | 0.670 | 0.552 | 0 | 0 | |
| plan | Subaru | 0.367 | 0.392 | 0.552 | **219** | **219** | 218 |
| plan | RAM | 0.647 | 0.670 | 0.552 | 0 | 0 | 0 |
| lead | both cars pooled | 2.421 | 2.987 | 1.541 | 0 | 0 | |
| lead | Subaru | 0.939 | 1.116 | 1.541 | **219** | **219** | 219 |
| lead | RAM | 2.655 | 2.987 | 1.541 | 0 | 0 | 0 |
| curvature | both cars pooled | 0.184 | 0.210 | 0.153 | 0 | 0 | |
| curvature | Subaru | 0.190 | 0.210 | 0.153 | 0 | 0 | 2 |
| curvature | RAM | 0.153 | 0.192 | 0.153 | 91 | 0 | 65 |

So the uncertainty is not silent. Compared with the Subaru, plan and lead uncertainty on CARLA are higher than anything in that recording. They stay inside the range of the RAM's real driving, which is why the pooled count is zero. No 95th-percentile limit taken from one car separated CARLA from the other car's real driving.

Along the blend from the Subaru recording, 78.5% of the frames lie above its 95th percentile at a blend of 0.225, and all of them from 0.725 on.

On v0.9.6 the pattern for plan and lead is the same (0 of 219 pooled, 219 of 219 above the Subaru's maximum); curvature exceeds the pooled limit on 30 frames.

Recompute: `python -m src.teardown` and `python -m src.teardown_v096` write these tables to [`report/teardown_results.md`](../report/teardown_results.md) and [`report/teardown_v096_results.md`](../report/teardown_v096_results.md). The shares along the blend come from `report/e4_collected.npz` and are pinned in `tests/test_teardown.py`.
