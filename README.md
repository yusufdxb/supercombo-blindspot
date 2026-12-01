# supercombo-blindspot

[![CI](https://github.com/yusufdxb/supercombo-blindspot/actions/workflows/ci.yml/badge.svg)](https://github.com/yusufdxb/supercombo-blindspot/actions/workflows/ci.yml)
&nbsp;[![openpilot](https://img.shields.io/badge/openpilot-v0.9.7%20%2F%20v0.9.6-1f6feb)](https://github.com/commaai/openpilot)
&nbsp;[![reproducible](https://img.shields.io/badge/reproducible-from%20cache-2da44e)](docs/DEVELOPMENT.md#reproducibility)

A teardown of `supercombo`, the neural network that drives [openpilot](https://github.com/commaai/openpilot), on CARLA-rendered input. The model's own uncertainty stays silent when it stops perceiving, so an external monitor watches its recurrent state. Full writeup: [Silent Collapse: A Distribution-Shift Teardown of a Production Driving Model](https://yusufdxb.github.io/papers/silent-collapse-distribution-shift-teardown.pdf).

<p align="center">
  <a href="https://youtu.be/tnM18XGbNMY">
    <img src="https://img.youtube.com/vi/tnM18XGbNMY/maxresdefault.jpg" width="42%" alt="Watch the demo: openpilot supercombo going blind in real time">
  </a>
  <br>
  <em>Watch the real model go blind (60 s). Real night and glare do not collapse it; the failure is sim-specific.</em>
</p>

## Headline result

**Catches a production driving model's silent collapse on CARLA-rendered input, at a 2.41% false-alarm rate on real driving.**<br><sub>A threshold on the rolling spread of openpilot v0.9.7's recurrent state fires on more than half of real-to-CARLA blended frames at blend 0.55, ahead of the output collapse near 0.78. 2.41% is the mean held-out false-positive rate over four real driving corpora, leave-one-corpus-out (95% CI 0 to 5.17%, worst fold 6.90%).</sub>

## What it does

- Reimplements openpilot v0.9.7 `supercombo` inference with parity checked against comma's own reference output.
- Compares real comma footage with CARLA renders, instrumenting every output and the internal state.
- Monitors the rolling spread of the 512-D recurrent state as an external collapse detector.
- Repeats the study on openpilot v0.9.6, real night footage and ImageNet-C corruptions to bound the claim.

## Results

| Measure | Value |
|---|---|
| Output readouts collapsing below 1% of real activity | 8 of 10 |
| Recurrent-state spread vs real (CARLA) | 0.00001x |
| CARLA frames above real-driving uncertainty p95 | 0 of 219 |
| Collapse onset (blend, transition width) | 0.78, 0.015 |
| Monitor fires on more than half of blended frames | blend 0.55 |
| Monitor mean held-out false-positive rate | 2.41% |
| Monitor false-positive rate on v0.9.6 | 33% |

## Quick start

```bash
pip install -r requirements-ci.txt matplotlib
python -m src.teardown      # output collapse, latent and uncertainty tables and figures, from the committed cache
python -m src.e4_interp     # real-to-CARLA blend sweep, from its cache
python -m pytest -q         # unit tests plus regression tests
```

No model, CARLA or GPU is needed. The full end-to-end run is in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#reproducibility) and [REPRODUCE.md](REPRODUCE.md).

## Architecture

- `src/state.py`, `src/parser.py`: parity-controlled `supercombo` inference and recurrent state.
- `src/teardown.py`, `src/e4_interp.py`: the collapse teardown and the real-to-CARLA blend sweep.
- `src/scenario.py`: the CARLA harness, kept as the control that exposed the result.
- `deploy/cpp/`: portable C++17 version of the monitor with a latency microbenchmark.
- Full layout: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#repository-layout).

## Validation

| Check | Result |
|---|---|
| Parity with comma's reference (real footage, 1159 frames) | 100% within 0.5 m/s2 |
| Parity on v0.9.6 (560 frames) | 100% within 0.5 m/s2 |
| Real night and glare footage, heads collapsing | 0 of 10 |
| Monitor on real night and glare footage | fires on 0% |
| C++ monitor vs Python reference | agrees to 3.4e-13 |
| C++ monitor time per frame (x86) | about 0.4 us |
| Tests on a fresh clone (CPU) | 317 passed, 27 skipped |

## Limitations

- The monitor is a collapse detector, not a general out-of-distribution detector: it largely misses photometric corruptions (15 ImageNet-C types, mean AUROC 0.52 to 0.74).
- On openpilot v0.9.6 the failure is chaotic amplification rather than collapse, and the monitor's false-positive rate is 33%. Only two model versions were tested, and only against CARLA.
- "Real" is four calibration corpora, so fleet-scale false alarms are likely higher than 2.41%. One real daytime segment intermittently trips the monitor for an unexplained reason.
- Early warning depends on the real-driving source: on a second vehicle the monitor fires later (blend 0.85) and gives no lead. Jetson Orin NX on-device timing has not been measured.
- The blend is a double exposure of two scenes, and the 0.015 transition width is an estimate within a single blend step.

## Documentation

- [docs/RESULTS.md](docs/RESULTS.md): every experiment with figures, the controls, and the generalization checks.
- [docs/VALIDATION.md](docs/VALIDATION.md): evidence per claim and the full list of limitations.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): reproduction, repository layout, environment, roadmap and attribution.
- [docs/evidence_register.md](docs/evidence_register.md): scoped public claims and wording to avoid.
- [docs/threat_model.md](docs/threat_model.md) and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): threat model and the reproduction paths.

MIT license, see [LICENSE](LICENSE). openpilot and `supercombo` belong to comma.ai; this is independent research, not affiliated with or endorsed by comma.ai.
