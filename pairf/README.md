# Running PAIRF

[English overview](../README.md) · [中文主页](../README.zh-CN.md) · [Analysis notes](analysis/说明.md)

Run the commands below from the repository root. Linux is recommended. Check out symlinks normally so the controller variants share the same observation and simulation code.

## 1. Inspect the recorded experiment

```bash
python pairf/demo.py
```

Python 3.10+ is sufficient. The script reads the three [weak47 logs](examples/weak47), checks that the first 31 frames agree, and reports the selected action and first collision from each run. It then pairs [episode summaries](analysis/isolation.csv) by scope, batch, family and scene. This path reads decisions already made. The final block reads the corrected A aggregate separately. The original paired analysis remains a record of the archived runs. See [manuscript checks and spatial comparison](publication/README.md).

## 2. Check prediction, dynamics and metrics

Use a separate environment for prediction and evaluation. The recorded runs used Python 3.12, PyTorch 2.3.1 and Shapely 2.1.1. CPU inference works for these checks.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r pairf/requirements.txt
python pairf/predict/test_encoder.py
python pairf/physics/test_capability.py
python pairf/analysis/check.py
```

The encoder test checks permutation invariance, masking, missing lane geometry and independence from future frames. The capability test samples combined acceleration at 1 ms intervals. The analysis script regenerates three CSV files in place from the archived scores and episode records. The replay AP input retains only group, contact label and two risk scores.

To redraw the action matrix, install Matplotlib 3.8+ and run `python docs/plot_choices.py`. Each tile reads the logged per-neighbor score for one maneuver. The controller combines scores within each response branch before averaging, so the largest displayed mean need not equal its ranking score.

## 3. Run inference on recorded observations

Install [CARLA 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15) locally. Set the paths below to your installation. The separate Python 3.7 environment needs the matching CARLA client and NumPy. The server can remain off for this step.

```bash
export CARLA_ROOT=/opt/carla
export CARLA_PYTHON=/opt/carla/py37/bin/python
export PAIR_PYTHON="$(command -v python)"
bash pairf/prepare_map.sh
python pairf/replay_decisions.py
```

The map script reads Town05.xodr from the simulator distribution and caches lane geometry locally. The observation replay restores the initial threat from the 0.75 s decision. It reruns each controller at 1.00, 1.25 and 1.50 s using only the preceding 17 observations including the current one. It checks the action, feasibility mask and scores against the logs. At 1.50 s the lateral targets are 0, −3.5 and +3.5 m, respectively.

## 4. Run a new six-vehicle simulation

Use a dedicated empty CARLA instance. The client loads Town05, sets synchronous stepping and changes weather and traffic lights. Background vehicles follow their own scripted routes and response rules. The controller receives observations via [stopping_bridge.py](closed/stopping_bridge.py).

```bash
export PORT=2000
bash pairf/simulate.sh closed grid weak47 no_steer only_primary lean
bash pairf/simulate.sh closed all confirm3_crossing6 strict lean
```

The first command runs the three columns of the braking demo. The second compares disabling and enabling the in-lane check. Each command prints its own output directory under `pairf/reruns/`. Sensor logs are gzip-compressed JSON. To score the first run, replace RUN_DIR with the printed path.

```bash
python pairf/evaluate_runs.py grid RUN_DIR --scene weak47
```

### Matched multi-vehicle ranking experiment

Use **same** for both policies here. Its [one-line change](isolate.diff) makes the baseline rank by the response-adjusted primary score. In **closed**, the demonstration baseline uses a conservative combination of fixed and responsive forecasts. The full policy (`lean`) is identical in both. Do not pool the two baselines.

```bash
bash pairf/simulate.sh same all ALL only_primary lean
bash pairf/simulate.sh same fresh ALL only_primary lean
```

Pass each printed directory separately to the evaluator.

```bash
python pairf/evaluate_runs.py all RUN_DIR_A
python pairf/evaluate_runs.py fresh RUN_DIR_B
```

The evaluator checks matched states up to the first actuator difference and writes trials, pairs and totals in a metrics subdirectory. The original [all.json](all.json) also includes three historical examples prefixed with `third_`. They are excluded from the 96 evaluated A starts. [fresh.json](fresh.json) contains 96 B starts. [grid.json](grid.json) contains 48 separate targeted braking cases. Only the first two groups contribute to the main comparison.

The archived [paired data](analysis/paired192.csv) identify the primary-only method as `one_responding`. For a given run, contact anywhere, contact-free passage and contact-free shortfall partition the outcomes. Ego and neighbor contacts can overlap. A hard-braking event requires a mean deceleration of at least 4 m/s² over 0.5 s before first contact or during the whole contact-free episode.

## 5. Train the trajectory encoder

Training requires CUDA and separately licensed [LevelX](https://levelxdata.com/) trajectories and maps. Under `risk_avoidability/highD_inD_exiD_rounD/`, provide `highD-dataset/highD-dataset-v1.0`, `inD-dataset`, `exiD-dataset` and `rounD-dataset`. See [prepare.py](predict/prepare.py) for file conventions. Keep the training output separate from the distributed checkpoints.

```bash
export PAIR_INPUTS="$(mktemp -d)/inputs"
export PAIR_TRAIN_OUT="$(mktemp -d)"
source pairf/predict/threads.sh
(cd risk_avoidability && python ../pairf/predict/prepare.py --train-only)
python pairf/predict/train.py 37
```

This prepares training, validation and calibration recordings without requiring the historical test index. The training script fits four input variants. The controller loads [axis37.pt](predict/axis37.pt) by default. See the [training trace](examples/axis37_training.json) for the distributed model.

Full historical replay, third-party planner comparisons and camera rendering require additional indices, external repositories, simulation logs or recordings. The archive scripts retain the original experiment layouts. They are separate from the self-contained checks in sections 1 and 2. Raw road recordings, CARLA assets, private documents and full run archives are excluded.
