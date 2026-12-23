# Development

Reproduction, repository layout, environment and roadmap, moved from the front page README.

## Roadmap

- Larger real calibration corpus (N=30-50) for a production-scale FPR.
- Jetson Orin NX on-device timing of the E6 monitor.
- Instrument comma's MetaDrive bridge.

## Reproducibility

**The teardown runs from a fresh clone**, without the model, CARLA, or multi-GB raw frames. It
re-derives every E1 / E2 / E3 / E4 table and figure from the committed output caches
(`report/teardown_collected.npz`, `report/e4_collected.npz`).

**Verification from a fresh clone.** The CPU suite runs against the committed caches and needs no
model, no CARLA, and no GPU. Measured on Python 3.10: `319 passed, 27 skipped, 7 deselected`, where
the skips are the GPU/CARLA collection paths and the deselections are the `slow` marker set in
`pytest.ini`.

Local runs (or [`REPRODUCE.md`](../REPRODUCE.md) for the full tiered guide):

```bash
pip install -r requirements-ci.txt matplotlib
python -m src.teardown      # E1/E2/E3 tables + figures, from the cache
python -m src.e4_interp     # E4 interpolation sweep, from its cache
python -m pytest -q         # unit tests + teardown and E4 regression tests
```

<details>
<summary><b>Full end-to-end run (model + CARLA + parity control)</b></summary>

Requires the full stack: Python 3.10 (for the CARLA 0.9.15 client), `supercombo.onnx`, the real
comma segments, and a CARLA frame capture.

- `supercombo.onnx` (51 MB): from the [openpilot v0.9.7 release](https://github.com/commaai/openpilot/releases/tag/v0.9.7), placed at `models/supercombo.onnx`.
- Real comma driving segments: `python -m scripts.fetch_upgrade_data` (also fetches v0.9.6 reference outputs).

```bash
uv venv --python 3.10 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

env -u PYTHONPATH .venv/bin/python -m src.run_parity         # parity control vs comma's reference
env -u PYTHONPATH .venv/bin/python -m src.teardown --collect # re-collect, then re-derive
```

`env -u PYTHONPATH` is required because a sourced ROS 2 environment otherwise shadows packages; the
project venv is self-contained.

**E5 / E7 / E4-RAM** collection requires GPU + CARLA / real data (`python -m src.e5_submodule
--collect`, `src.e7_corruption --collect`, `src.e4_ram --collect`); analysis runs from cache without
either dependency. These large caches are regenerated via `--collect` rather than shipped.

**2026 upgrade (v0.9.6, real weather, conformal, deployment).** `python -m scripts.fetch_upgrade_data`
re-fetches the v0.9.6 ONNX, comma's v0.9.6 reference, and the real night/glare/control segments
(none redistributed). Then:

```bash
env -u PYTHONPATH .venv/bin/python -m src.run_parity --model v096   # v0.9.6 parity gate
python -m src.conformal_results && python -m src.lead_time          # conformal + lead-time, from caches
( cd deploy/cpp && make )                                           # C++ E6 latency microbenchmark
```
</details>

## Repository layout

| Path | Contents |
|---|---|
| `src/state.py`, `src/parser.py`, `src/constants.py` | parity-controlled `supercombo` inference + recurrent state |
| `src/run_parity.py`, `src/warped_preprocessor.py`, `src/transformations.py` | real-footage parity pipeline (calibrated warp) |
| `src/probe_model.py`, `src/teardown.py` | the E1 / E2 / E3 distribution-shift teardown |
| `src/e4_interp.py`, `report/e4_collected.npz` | E4 real-to-sim interpolation sweep + cached outputs |
| `src/e4_ram.py` | E4-RAM vehicle-invariance sweep |
| `src/e7_corruption.py` | E7 ImageNet-C corruption sweep |
| `src/ablations.py` | KNN k-sensitivity and E6 window-size sweeps |
| `src/scenario.py`, `src/sim_preprocessor.py`, `src/path_sampling.py` | CARLA reproduction harness (the control) |
| `src/scout_phantom.py` | phantom-brake scout for real comma drives |
| `report/teardown_collected.npz` | cached per-frame model outputs (E1/E2/E3 re-derive from this) |
| `report/figures/`, `report/*.md` | figures and per-experiment result tables |
| `docs/evidence_register.md` | scoped public claims, evidence sources, and unsupported wording |
| `deploy/cpp/` | portable C++17 E6 monitor + latency microbenchmark |
| `references/openpilot-v0.9.7/` | vendored openpilot v0.9.7 source (parity reference) |
| `paper/manuscript.md` | manuscript source; not submitted |
| [full writeup (PDF)](https://yusufdxb.github.io/papers/silent-collapse-distribution-shift-teardown.pdf) | rendered writeup, hosted on the portfolio site |

## Figure notes

- `report/figures/e8_demo.png` and its copy in `report/figures_print/`: on 23 December 2026 the heading was
  replaced by editing the pixels of the title strip, because the figure's input cache (`report/e7_collected.npz`) is
  not in the repository. Bars, curves, axes and values are untouched. `src/e8_pca_hybrid.py` carries the new heading
  for the next full redraw.
- `e3_confidence.png`, `e3_confidence_v096.png` and `hero.png` in both folders were redrawn on the same day from the
  committed data, with corrected labels and the same values.

## Environment

openpilot **v0.9.7** (`supercombo.onnx`, 51 MB, from the v0.9.7 tag) and **v0.9.6** (upgrade
section); onnxruntime-gpu **1.23.2** with `ORT_DISABLE_ALL` graph optimization; Python **3.10**;
CARLA **0.9.15**. On the tested NVIDIA GPU, the first inference pays a ~28 s PTX JIT,
thereafter ~2 ms/frame.

## Attribution and disclaimer

openpilot and `supercombo` are the property of comma.ai and are vendored here under their respective
terms for parity-reference purposes only. This is independent research, not affiliated with or
endorsed by comma.ai.

## Quick start and code map

```bash
pip install -r requirements-ci.txt matplotlib
python -m src.teardown      # output collapse, latent and uncertainty tables and figures, from the committed cache
python -m src.e4_interp     # real-to-CARLA blend sweep, from its cache
python -m pytest -q         # unit tests plus regression tests
```

No model, CARLA or GPU is needed. The full end-to-end run is in [docs/DEVELOPMENT.md](DEVELOPMENT.md#reproducibility) and [REPRODUCE.md](../REPRODUCE.md).

- `src/state.py`, `src/parser.py`: parity-controlled `supercombo` inference and recurrent state.
- `src/teardown.py`, `src/e4_interp.py`: the collapse teardown and the real-to-CARLA blend sweep.
- `src/scenario.py`: the CARLA harness, kept as the control that exposed the result.
- `deploy/cpp/`: portable C++17 version of the monitor with a latency microbenchmark.
- Full layout: [docs/DEVELOPMENT.md](DEVELOPMENT.md#repository-layout).

- Reimplements openpilot v0.9.7 `supercombo` inference, parity-checked against comma's reference output.
- Compares real comma footage with CARLA renders, instrumenting every output.
- Monitors the rolling spread of the 512-D recurrent state as an external collapse detector.
- Repeats the study on v0.9.6, real night footage and ImageNet-C corruptions.
