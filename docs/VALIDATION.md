# Validation

Evidence per claim, and the full list of limitations.

## Evidence per claim

Each claim, its evidence and where it was measured. Claim boundaries are registered in [`evidence_register.md`](evidence_register.md).

| Component | Evidence | Environment |
|---|---|---|
| E1 output collapse | 8/10 tracked output readouts fall below 1% of real activity | openpilot v0.9.7, CARLA renders vs real comma footage (Subaru/RAM) |
| E2 latent-space OOD | The recurrent feature reaches 87.9% in-sample centroid-direction classification accuracy against real (d'=2.19); held-out evidence is the LOCO analysis, not this number | openpilot v0.9.7, CARLA vs real (Subaru/RAM) |
| E3 uncertainty | Exported uncertainty heads rise 1.20-1.84× against both cars pooled; 0/219 CARLA frames exceed the p95 of Subaru and RAM pooled; against the Subaru alone, plan and lead exceed its maximum on 219/219 | openpilot v0.9.7, CARLA (Subaru/RAM) |
| E4 onset | Hard discontinuity on Subaru (width 0.015); gradient on RAM (width 0.274) | openpilot v0.9.7, real-to-CARLA blend |
| Uncertainty on v0.9.6 | 0/219 CARLA frames exceed the pooled p95 for plan and lead, 30/219 for curvature; against the Subaru alone, plan and lead exceed its maximum on 219/219. The internal feature space separates the two in-sample (d'=6.8, 100% centroid-direction accuracy) | openpilot v0.9.6, CARLA vs real |
| Pixel-statistic and warp controls (E9, E9b) | Matching CARLA's low-level pixel statistics (moment / marginal-histogram / low-frequency Fourier) does not lift the recurrent freeze, though output quiescence partly recovers (readouts below 1% fall 8/10 to 1-3/10). The zero-calibration warp applied to real footage does not collapse it (0/10 readouts below either threshold, though 89.4% separable); CARLA still freezes under the identical warp. Neither is sufficient to explain the freeze | openpilot v0.9.7, real footage and CARLA |
| v0.9.6 failure mode | 1/10 heads collapse (vs 8/10 on v0.9.7); the model fails by chaotic amplification. The E6 monitor shows 33% LOCO FPR vs 2.4% on v0.9.7 | openpilot v0.9.6, CARLA |
| E6 monitor | The rolling recurrent-spread detector is a collapse detector; E7 shows photometric corruptions evade it (mean AUROC 0.52-0.74) | v0.9.7, real corpora and ImageNet-C |
| E6 calibration scaling | Expanding clean-real calibration from N=2 to N=4 moved the LOCO mean FPR from 1.03% to 2.41% (95% CI [0%, 5.17%], 6.90% maximum on the ram fold) | Four real corpora, leave-one-corpus-out |


## Limitations

- Two model versions tested (v0.9.7, v0.9.6); v0.9.6 fails by chaotic amplification rather than
  collapse, and the monitor does not transfer. No Tesla, Mobileye, Waymo, or research stack tested.
- "Real" denotes a small set of calibration segments (N=4 LOCO). Fleet-scale FPR is likely higher than the 2.41% measured here, and quoting a production FPR needs a larger real corpus.
- One real daytime-dry segment intermittently enters a near-zero recurrent attractor (E6 fires on 60.34% of analyzed frames) under clean, correctly-warped input. The trigger is unexplained; an initial steer/speed hypothesis was falsified.
- CARLA only. comma's MetaDrive bridge exhibits consistent erratic behavior (#31711) but is not
  instrumented here.
- E5 localizes the collapse downstream of the encoder; submodule probing pins discontinuity entry to
  `summarizer_div` (the VAE-mu bottleneck, discontinuity alpha 0.900) with amplification at
  `action_block_body` (discontinuity alpha 0.500) via the `prev_desired_curv` feedback loop. The
  summarizer's `mu / sigma` division means part of the apparent collapse could reflect variance
  normalization rather than information loss.
- E4-RAM shows the discontinuity/gradient distinction to be segment-dependent; E6's early-warning
  headroom does not generalize without per-source re-calibration.
- E7 shows E6 to be a collapse detector, not a universal OOD detector; a production system requires
  complementary detectors.
- E4's interpolation superimposes two scenes (a double-exposure), making it an overlay-interference
  probe rather than a photometric sim-to-real morph. Its 0.015 transition width is a
  linear-interpolation estimate within a single 0.025-wide alpha step.

## Checks in brief

| Check | Result |
|---|---|
| Parity with comma's reference (real footage, 1159 frames) | 100% within 0.5 m/s2 |
| Parity on v0.9.6 (560 frames) | 100% within 0.5 m/s2 |
| Two real night and glare recordings, heads collapsing | 0 of 10 |
| Monitor on the same two recordings | fires on 0% |
| C++ monitor vs Python reference | agrees to 3.4e-13 |
| C++ monitor time per frame (x86) | about 0.4 us |
| Tests on a fresh clone (CPU) | 319 passed, 27 skipped |

## Limitations in brief

- The monitor is a collapse detector, not a general out-of-distribution detector: it largely misses photometric corruptions (15 ImageNet-C types, mean AUROC 0.52 to 0.74).
- On openpilot v0.9.6 the failure is chaotic amplification rather than collapse, and the monitor's false-positive rate is 33%. Only two model versions were tested, and only against CARLA.
- "Real" is four calibration corpora, so fleet-scale false alarms are likely higher than 2.41%. One real daytime segment outside the four corpora trips the monitor on 60% of its frames, for an unexplained reason.
- Early warning depends on the real-driving source: on a second vehicle (RAM) the collapse arrives gradually (width 0.274) and the monitor fires later (blend 0.85), giving no lead. Jetson Orin NX on-device timing has not been measured (see the [roadmap](DEVELOPMENT.md#roadmap)).
- The blend is a double exposure of two scenes, and the 0.015 transition width is an estimate within a single blend step.
