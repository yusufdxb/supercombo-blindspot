# Teardown results (v0.9.6)

Real: Subaru + RAM segments (320 frames captured, 100 warmup discarded; 319 stored after pair-processing, 219 analysis frames). CARLA: 319 stored clean-road frames. supercombo openpilot v0.9.6.

## E1  output collapse map

| head | real activity | CARLA activity | CARLA/real | collapsed elems | state |
|---|---|---|---|---|---|
| accel_t0 | 0.5412 | 0.2335 | 0.4315 | 0% | alive |
| desired_curv | 0.0811 | 0.0767 | 0.9461 | 0% | alive |
| lead_prob | 0.4460 | 0.0162 | 0.0363 | 100% | **COLLAPSED** |
| plan | 1343.4014 | 315.5723 | 0.2349 | 0% | alive |
| lane_lines | 517.7581 | 721.5779 | 1.3937 | 0% | alive |
| road_edges | 459.6908 | 335.2443 | 0.7293 | 0% | alive |
| lead | 297.6508 | 49.3049 | 0.1656 | 73% | alive |
| pose | 6.3677 | 0.7918 | 0.1243 | 100% | alive |
| desire_state | 0.0334 | 0.2278 | 6.8283 | 50% | alive |
| meta | 4.4454 | 2.1171 | 0.4763 | 25% | alive |

## E2  internal feature-space OOD

- CARLA feature spread is **0.44269x** the real spread (trace of `hidden_state` covariance).
- real vs CARLA separability **100.0%**, d' = **6.77** along the centroid-difference direction.

## E3  confidence response

| head | output retained | pred. unc. real | pred. unc. CARLA | unc. ratio | CARLA above real p95 |
|---|---|---|---|---|---|
| plan | 23.5% | 0.4322 | 0.4855 | 1.12x | 0% |
| lead | 16.6% | 1.7033 | 1.5751 | 0.92x | 0% |
| desired_curv | 94.6% | 0.0975 | 0.0939 | 0.96x | 14% |

## E3  by real reference

The same CARLA frames against each real recording. Counts are of 219 frames. The last column is the other car's real frames above the same p95.

| head | real reference | mean | p95 | max | CARLA mean | CARLA above p95 | CARLA above max | other car above p95 |
|---|---|---|---|---|---|---|---|---|
| plan | Subaru + RAM | 0.4322 | 0.7126 | 0.7762 | 0.4855 | 0 | 0 |  |
| plan | Subaru | 0.2977 | 0.3259 | 0.4034 | 0.4855 | 219 | 219 | 219 |
| plan | RAM | 0.5668 | 0.7414 | 0.7762 | 0.4855 | 0 | 0 | 0 |
| lead | Subaru + RAM | 1.7033 | 3.1533 | 3.3504 | 1.5751 | 0 | 0 |  |
| lead | Subaru | 1.0441 | 1.0914 | 1.1493 | 1.5751 | 219 | 219 | 219 |
| lead | RAM | 2.3626 | 3.2177 | 3.3504 | 1.5751 | 0 | 0 | 0 |
| desired_curv | Subaru + RAM | 0.0975 | 0.1252 | 0.1458 | 0.0939 | 30 | 2 |  |
| desired_curv | Subaru | 0.1092 | 0.1299 | 0.1458 | 0.0939 | 24 | 2 | 0 |
| desired_curv | RAM | 0.0859 | 0.1113 | 0.1223 | 0.0939 | 48 | 35 | 120 |
