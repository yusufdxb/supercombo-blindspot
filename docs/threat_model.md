# Threat Model

This document states the runtime failure mode Phantom-Braking targets, the defenses an openpilot-class stack actually deploys against that failure, why each of those defenses misses the mode we observe, and the role of E6 as a complementary monitor.

## 1. Threat

A production driving model is used in a visual context shifted from its training distribution (rendered simulation, heavy weather, glare, novel geography, sensor degradation). The failure below was sustained only on rendered simulation; most of the other shifts were not tested. On CARLA renders, openpilot v0.9.7 shows three things together:

- **Output collapse to a constant.** Per E1, on CARLA-clean inputs 8 of 10 supercombo output heads drop to under 1% of their real-driving temporal activity, with CARLA-to-real activity ratios between 0.0018 and 0.0076 across plan, lane_lines, road_edges, lead, lead_prob, desired_curv, accel_t0, and desire_state. The outputs become a frozen, plausible-looking constant.
- **No uncertainty limit that carries over.** Per E3, predictive-uncertainty heads ratio between 1.20x and 1.84x of real (plan, lead, desired_curv), and 0% of CARLA frames exceed the p95 of Subaru and RAM pooled on any of these heads. Against the Subaru alone, plan and lead exceed that car's maximum on 100% of CARLA frames, but the same limit flags nearly every real RAM frame.
- **Recurrent state freezes.** Per E4, feature spread (trace of recurrent-state covariance over a window) crashes from 0.25 at alpha=0.0 to 0.00 by alpha=0.78. The state no longer varies with the input.

The centerpiece is E3: the in-model uncertainty that downstream code could use to detect this condition does move, but whether it crosses a limit depends on the real recording that sets the limit.

## 2. Existing defenses, and why they miss this mode

Output-side runtime monitors are the standard defense in shipped driving stacks. The arguments below follow from the measured activity and uncertainty; apart from the uncertainty limits, no such monitor was run.

- **Predictive-uncertainty heads.** Direct E3 evidence: ratios 1.20-1.84x of real, 0% of CARLA frames above the pooled real p95. A threshold tuned on both cars pooled, or on the RAM, does not fire on plan or lead. One tuned on the Subaru fires on every CARLA frame and on nearly every real RAM frame. This is the defense closest to a learned OOD detector inside supercombo, and it has no limit that worked for both cars.
- **Plan-feasibility and plausibility limits (steering rate, accel bounds, lateral acceleration caps).** Per E1, the plan and accel_t0 outputs collapse toward zero (plan activity 0.0057x real, accel_t0 activity 0.0040x real). A zero-magnitude plan does not violate plausibility limits; it looks like a stationary scene with no required action. Plausibility passes.
- **Output-disagreement / temporal-consistency checks (frame-to-frame jitter, output variance).** Once outputs freeze (E1 activity ratios under 1%), temporal variance drops, not rises. A jitter monitor would interpret the freeze as the system being more stable, not less.
- **Ensembles on the same architecture.** E5 localizes the collapse downstream of the vision encoder (per-stage activity ratios at alpha=1: head 2.14, stem 1.43, stage3 2.06). E5 submodule probing (`report/e5_submodule_results.md`) further pins the cliff entry to `summarizer_div` (the VAE-mu bottleneck, cliff alpha 0.900), with amplification at `action_block_body` (cliff alpha 0.500) due to the `prev_desired_curv` feedback loop. The transformer + reduce-sum stage is a passive relay. An ensemble of the same architecture trained on the same data would share the same downstream collapse path.
- **Input-side image quality checks (blur, exposure, sensor noise).** CARLA-clean is sharper, more uniform, and less noisy than real driving footage. Input-quality monitors will rate it as good.

From these arguments, plausibility, jitter and image-quality checks would treat the collapse as a benign quiet scene. A monitor for unusually low output activity is the obvious counterexample; it was not built or tested.

## 3. Our claim (E6)

An internal-feature monitor over the recurrent state catches the CARLA condition before outputs collapse on the Subaru blend. On the RAM blend it gives no lead.

- Monitored quantity: rolling temporal spread of the 512-D recurrent feature vector emitted by supercombo (`src/e6_detector.py`).
- Threshold calibration: leave-one-corpus-out across {subaru, ram}. LOCO mean FPR 1.03%, LOCO max FPR 2.07% (N=2 real corpora; variance is not meaningfully reportable at two folds). With four corpora the mean is 2.41% and the maximum 6.90% (`report/corpus_scaling_results.md`).
- Detector response on the E4 sweep: fires (>50% of frames flagged) at alpha = 0.550.
- Output cliff on the same sweep (E4): output activity falls from 0.9x to 0.1x of real over alpha 0.784 to 0.799.
- Gap: detector at alpha=0.55, cliff at alpha=0.78. The detector fires roughly 0.23 in alpha-units before the cliff.

The claim is not that E6 replaces output-side monitors. It is that the model's own internal features carry an OOD signal whose calibration held across the real recordings better than the uncertainty heads' did, and that an internal-feature monitor is a complementary safety layer: cheap (one forward pass already happening, one O(d) statistic per frame), shipped-model compatible (no retraining, no architectural change), and calibrated against real-driving FPR rather than against simulated negatives.

## 4. Limitations

- **Two model versions.** The claims above are for supercombo v0.9.7. v0.9.6 behaves differently (`report/teardown_v096_results.md`). We have not tested later openpilot models, Tesla, Mobileye, Waymo, or any research IL stack.
- **N=1 OOD axis.** CARLA-clean is a known extreme distribution shift (synthetic rendering, simplified textures, no real sensor noise, no weather). It is the easiest case in which to find a cliff. We do not claim E6 generalizes to harder real-world shifts on present evidence.
- **Limited real-world OOD validation.** Two real night and glare recordings have been tested and do not induce the collapse (`report/real_weather_results.md`); rain, fog, novel geography, sensor degradation, and adversarial perturbations on real footage remain project-pending. Generalizing E6 across simulator engines and real-world OOD stimuli is the stated next step.
- **E5 layer localization is partial.** Per-stage cliff-alpha values are nan in `report/e5_results.md`; we conclude the collapse is downstream of the encoder by ruling out the encoder, not by pinning the collapse to a specific recurrent submodule. Pinning is also project-pending.
- **In-sample vs LOCO FPR.** In-sample FPR is 1.15% (definitional, not a generalization claim). LOCO max is 2.07% on the ram corpus. With only two real corpora the LOCO estimate has high variance; a third corpus is needed before quoting a single FPR.

## 5. Safety implication

Simulation-based validation of a driving model can give false confidence when the simulator is OOD to the model under test. E1-E4 show that supercombo v0.9.7's outputs collapse on clean CARLA input, and E3 shows that its uncertainty heads give no limit that flags the condition for both cars without false alarms. A safety case that relies on such a limit could miss this failure mode. A runtime monitor on the model's internal features, of the kind E6 demonstrates, is a cheap complement: one O(d) statistic per inference, with a 2.41% mean held-out false-positive rate over four real recordings (worst 6.90%). On the Subaru blend it fires roughly 0.23 alpha-units before the outputs cliff; on the RAM blend it gives no lead.
