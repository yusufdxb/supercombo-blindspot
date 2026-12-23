# Blindspot

What does openpilot's driving model do when it looks at a simulator? On CARLA's rendered road it predicts nearly the same path for every picture. I measured how that happens and built a monitor that notices it.

<a href="docs/RESULTS.md"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/paths-dark.svg"><img src="docs/figures/paths-light.svg" alt="Twenty predicted paths on a real road differ from each other and reach beyond 300 m. Twenty paths on CARLA's rendered road lie on top of each other and end at 100 m."></picture></a>
<sub>Predicted paths seen from above, for 20 of 219 frames each. The sideways scale is enlarged.</sub>

| openpilot 0.9.7, 219 frames each | Real road | CARLA |
|---|---|---|
| Spread of where the predicted path ends (standard deviation, Subaru drive) | 8.8 m | **0.46 m** |
| Outputs that nearly stop changing (below 1% of their real activity) | none | **8 of 10** |

The monitor's false-alarm rate on held-out real driving is 2.41%, the mean over four recordings (95% interval 0 to 5.17%). The collapse was measured on simulated input; in two real night and glare recordings, none of the outputs collapses. One clean daytime recording does trigger the monitor, on 60% of its frames, for a reason still unknown.

## What I built

- **The model outside the car:** openpilot's network with its preprocessing and memory. It matches comma's own reference on 1,159 real frames within 0.5 m/s2.
- **A blend from real to simulated,** in 29 steps. The path keeps moving until about 78% simulator, then freezes.
- **The location of the failure.** The image encoder stays active; the network's memory, a state of 512 numbers, collapses to a point.
- **The monitor.** It watches how much that state varies and fires on most frames at 55% simulator, before the outputs freeze (on one of two source cars).
- **A C++17 version** that takes about 0.4 us per frame on a desktop.

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/flow-dark.svg"><img src="docs/figures/flow-light.svg" alt="Camera frames enter the driving model. The monitor reads its recurrent state and raises an alarm when the state stops varying."></picture>

## Run it

The tables and figures rebuild from committed data, without the model, CARLA or a GPU:

```bash
git clone https://github.com/yusufdxb/supercombo-blindspot.git
cd supercombo-blindspot
pip install -r requirements-ci.txt
python -m src.teardown
python -m src.e4_interp
```

## Evidence

[Every experiment](docs/RESULTS.md) · [What the model's uncertainty does](docs/RESULTS.md#the-uncertainty-result-depends-on-the-comparison) · [Validation and limitations](docs/VALIDATION.md) · [Reproduction](docs/DEVELOPMENT.md) · [Paper](https://yusufdxb.github.io/papers/silent-collapse-distribution-shift-teardown.pdf)

MIT license. openpilot and `supercombo` belong to comma.ai; this is independent research.
