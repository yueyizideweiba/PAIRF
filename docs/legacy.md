# PAIRF · Earlier experiment archive

Action-conditioned collision risk and maneuver selection for multi-vehicle traffic.

This repository contains the trajectory forecasters, geometry, risk decomposition, planning variants and evaluation scripts. The ego controller changes only the ego vehicle's action. Other agents use their own observations and response models in interactive tests. Recorded-neighbor replay is a separate protocol.

## Run an interactive experiment

The four-vehicle simulator uses GCC with C++17 support, Bash, gzip and Python with NumPy, pandas and SciPy. No GPU or dataset is required.

```bash
python -m pip install numpy pandas scipy
cd risk_avoidability/revision/独立响应版/study/continuous
bash run.sh
python analyze.py
```

For a small execution check, compile with `g++ -std=c++17 -O3 trial.cpp -o driver` and run `./driver 9 4 76186383`. The statistics script expects the entire batch. Repeat the full commands in the adjacent `confirmation` directory for the held-out response profiles. The local `plan.txt` and `frozen.sha256` identify the inputs and protocol for each batch.

## Code map

| Directory | Contents |
|---|---|
| `risk_avoidability` | Risk fields, maneuver geometry, avoidability levels, forecasting, training utilities and tests |
| `risk_avoidability/revision/paper` | Recorded trajectory evaluation, field construction and scoring |
| `risk_avoidability/revision/独立响应版/study` | Paired four-vehicle experiments, response inference, ablations, episode statistics and first-event diagnostics |
| `risk_avoidability/revision/独立响应版/crash` | 100-Car naturalistic crash reconstruction and independent follower models |
| `risk_avoidability/revision/独立响应版/carla` | Town01 and Town02 routes, autonomous background traffic, ego control, camera capture and road checks |
| `risk_avoidability/revision/独立响应版/public` | BehaviorBench adapters, screening, original planner calls, proposal diagnostics and paired evaluation |
| `field20`, `field25` | Earlier simulation and prediction dependencies |
| `studio/backend` | DGGT Studio risk and traffic integration modules |

Previous experimental implementations are retained for source comparison. The original snapshot did not contain the DGGT renderer, private drafts, raw recordings, generated reports, trained weights, experiment outputs or third-party packages. Scripts for archived evaluations refer to inputs in the corresponding experiment bundle. The Study CSV files can also be regenerated for each new batch with its own run script. Never compare unmatched episode indices across different scenario families.

## Data and simulators

- [100-Car Data, Virginia Tech Transportation Institute](https://doi.org/10.15787/VTT1/CEU6RB). The crash workflow uses longitudinal observations, with scripted responses clearly distinguished from measured vehicle states.
- [BehaviorBench](https://github.com/boschresearch/behavior-bench/tree/549e8befbf17d382b2ff73a4d7728e8da1d05174), [GPUDrive](https://huggingface.co/datasets/EMERGE-lab/GPUDrive) and [nuPlan MiniSet](https://huggingface.co/datasets/EMERGE-lab/GPUDrive-NuPlan-MiniSet). External code, weights and map subsets have separate terms.
- [CARLA](https://carla.org/) and [LevelX](https://levelxdata.com/). Set local paths and obtain dataset permissions before running the corresponding workflows.

See LICENSE and NOTICE for project notices. This is research software for offline evaluation and simulation.

The standalone source copy uses generic system paths where an older script had a machine-specific default. Input hashes for simulations belong to the archived experiment bundle. The four-vehicle C++ and analysis files have identical contents in the source copy. No installation of the upstream driving simulator is needed for that test.
