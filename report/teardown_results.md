# Teardown results

Real: Subaru + RAM segments (320 frames captured, 100 warmup discarded; 319 stored after pair-processing, 219 analysis frames). CARLA: 319 stored clean-road frames. supercombo openpilot v0.9.7.

## E1  output collapse map

| head | real activity | CARLA activity | CARLA/real | collapsed elems | state |
|---|---|---|---|---|---|
| accel_t0 | 0.3277 | 0.0013 | 0.0040 | 100% | **COLLAPSED** |
| desired_curv | 0.1318 | 0.0002 | 0.0018 | 100% | **COLLAPSED** |
| lead_prob | 0.1974 | 0.0011 | 0.0058 | 100% | **COLLAPSED** |
| plan | 1193.8486 | 6.8342 | 0.0057 | 100% | **COLLAPSED** |
| lane_lines | 267.9777 | 1.4401 | 0.0054 | 100% | **COLLAPSED** |
| road_edges | 280.3987 | 2.1272 | 0.0076 | 100% | **COLLAPSED** |
| lead | 232.3695 | 0.9693 | 0.0042 | 100% | **COLLAPSED** |
| pose | 5.3518 | 0.9572 | 0.1788 | 100% | alive |
| desire_state | 0.3312 | 0.0016 | 0.0049 | 100% | **COLLAPSED** |
| meta | 4.0278 | 2.8924 | 0.7181 | 24% | alive |

## E2  internal feature-space OOD

- CARLA feature spread is **0.00001x** the real spread (trace of `hidden_state` covariance).
- real vs CARLA separability **87.9%**, d' = **2.19** along the centroid-difference direction.

## E3  confidence response

| head | output retained | pred. unc. real | pred. unc. CARLA | unc. ratio | CARLA above real p95 |
|---|---|---|---|---|---|
| plan | 0.6% | 0.4103 | 0.5522 | 1.35x | 0% |
| lead | 0.4% | 1.2832 | 1.5412 | 1.20x | 0% |
| desired_curv | 0.2% | 0.0833 | 0.1534 | 1.84x | 0% |

## E3  by real reference

The same CARLA frames against each real recording. Counts are of 219 frames. The last column is the other car's real frames above the same p95.

| head | real reference | mean | p95 | max | CARLA mean | CARLA above p95 | CARLA above max | other car above p95 |
|---|---|---|---|---|---|---|---|---|
| plan | Subaru + RAM | 0.4103 | 0.6349 | 0.6699 | 0.5522 | 0 | 0 |  |
| plan | Subaru | 0.3253 | 0.3675 | 0.3924 | 0.5522 | 219 | 219 | 218 |
| plan | RAM | 0.4952 | 0.6469 | 0.6699 | 0.5522 | 0 | 0 | 0 |
| lead | Subaru + RAM | 1.2832 | 2.4206 | 2.9874 | 1.5412 | 0 | 0 |  |
| lead | Subaru | 0.8471 | 0.9393 | 1.1158 | 1.5412 | 219 | 219 | 219 |
| lead | RAM | 1.7192 | 2.6549 | 2.9874 | 1.5412 | 0 | 0 | 0 |
| desired_curv | Subaru + RAM | 0.0833 | 0.1840 | 0.2104 | 0.1534 | 0 | 0 |  |
| desired_curv | Subaru | 0.0891 | 0.1896 | 0.2104 | 0.1534 | 0 | 0 | 2 |
| desired_curv | RAM | 0.0775 | 0.1532 | 0.1922 | 0.1534 | 91 | 0 | 65 |
