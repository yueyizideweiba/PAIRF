<div align="center">

# PAIRF

**Paired Action-Indexed Risk Field**

Action-conditioned collision risk and risk transfer in multi-vehicle traffic

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Results](#results-by-cohort) · [CARLA guide](pairf/README.md) · [Model weights](pairf/predict/axis37.pt)

</div>

**Two lane changes can clear the same obstacle and leave very different stopping distances for the driver behind.** PAIRF evaluates braking, steering and combined maneuvers for the ego vehicle. It tracks which vehicles each maneuver brings closer to contact.

![Three CARLA runs from the same start. Braking alone hits X, steering left hits Y, and steering right clears both.](docs/media/braking.gif)

**CARLA Town05 · Six vehicles · One initial state**  The yellow car **E** is the only vehicle controlled by PAIRF. The red lead vehicle **X** brakes at 1.00 s. Blue **Y** approaches from the rear left. Each panel stops at the first ego contact or the end of the run. Read the simulation clock above each panel.

| At 1.50 s | Ego maneuver | First contact |
|---|---|---|
| (a) Braking only | Stay in lane | E–X at 4.75 s |
| (b) Rank by the primary threat | Brake and move left | E–Y at 2.95 s |
| (c) **PAIRF** | **Brake and move right** | **None in 6.75 s** |

All three controllers request **5.5 m/s²** of braking at that instant. The left maneuver scores slightly better against X, but Y is closing at **5.42 m/s** relative to E. Moving left puts E directly in Y’s path. [Inspect the three logs](pairf/examples/weak47) · [Decision values](pairf/examples/weak47_decision.csv)

## Inside the decision

![Logged scores for three lane targets and six braking levels, separated by the lead and rear-left vehicles.](docs/media/choices.png)

Each cell represents one candidate at 1.50 s. Read the same cell in both panels. At maximum requested braking, moving left or right gives nearly identical scores for **X** (0.103 vs 0.108). For **Y**, the scores are **1.000 vs 0.000**. The gold outline marks the selected maneuver. These are predicted proximity scores on a 0–1 scale. A value of 1 is not a measured collision probability. [Regenerate this figure](docs/plot_choices.py)

### From observations to control

1. **Predict motion.** The [trajectory encoder](pairf/predict/train.py) combines motion history, interactions with up to four neighbors and local lane geometry. It predicts eight trajectory branches and a mismatch weight.
2. **Check available maneuvers.** In recorded-trajectory replay, [physical screening](pairf/physics/capability.py) checks road support, braking, lateral acceleration and combined tire demand. The decision rule first tests continued motion, then mild maneuvers, then the full feasible set. If none meets the budget, it reports the residual risk.
3. **Trace risk transfer.** In [replay](pairf/predict/pairf_inference.py), the reference and candidate share the same sampled neighbor paths. For each neighbor, the planner can distinguish contacts removed from contacts introduced. In [closed loop](pairf/closed/compact.py), it predicts responses to each candidate and scores the most exposed ego–neighbor pair within each response hypothesis. The simulator runs [background drivers](pairf/closed/traffic.py) independently.

The two protocols use different action sets. Replay compares 20 maneuvers at two delays. The six-car controller replans every 0.25 s with up to 18 candidates and a 4.2 s prediction horizon.

## When staying in lane works better

<div align="center">
<img src="docs/media/crossing.gif" width="658" alt="CARLA crossing. Without an in-lane recheck the ego car turns into Y. With the check it slows in its lane and lets X cross.">
</div>

**CARLA Town05 · Crossing traffic**  At 2.75 s, every lane change that clears X leaves a high score against another vehicle. Disabling the in-lane check sends E left into Y at 4.15 s. With the check enabled, E requests 1.5 m/s² of braking, lets X cross and advances 59.48 m. The same principle that favored a lane change in the first example favors **waiting in lane** here.

## Results by cohort

Two groups of 96 starting conditions each cover sudden braking, merging, crossing and oncoming left turns. Each group has 24 starts per scenario type. Group B uses new seeds on the same map. Candidate generation, response hypotheses and safety checks are held fixed. [Only the ranking target changes](pairf/isolate.diff).

| Group | Ranking target | Ego contact ↓ | Other vehicles in contact ↓ | Any contact ↓ | Passed ↑ | Short of 45 m | Hard braking ↓ |
|:--|:--|--:|--:|--:|--:|--:|--:|
| A | Primary threat | 18 | 12 | 30 | 49 | 17 | 27 |
| A | **PAIRF** | **0** | 9 | **9** | **74** | 13 | 26 |
| B | Primary threat | 17 | 15 | 32 | 55 | 9 | 21 |
| B | **PAIRF** | **0** | 15 | **15** | **70** | 11 | 28 |

[Manuscript results](pairf/publication/results.py) use the [author-supplied PAIRF aggregate for A](pairf/publication/pairf_A.csv). The archived A runs yielded 12 episodes with contact and 67 passes. No replacement episode logs are available for A, so matched claims apply only to B. In the 96 matched B starts, all 17 baseline ego contacts became contact-free passes. Contacts between other vehicles were unchanged per episode.

Each row counts episodes. Contact anywhere, contact-free passage of at least 45 m along the route within 6.75 s, and contact-free shortfall sum to 96. The braking demo comes from a separate 48-case grid. The crossing demo illustrates an in-lane check ablation in group A.

[Archived pairs](pairf/analysis/paired192.csv) · [First decision differences](pairf/analysis/isolation_pairs.csv) · [Ablations](pairf/analysis/trials.csv) · [Evaluation code](pairf/evaluate_runs.py)

## Quick start

Run the archived example and compare archived and manuscript counts with Python 3.10+ and the standard library.

```bash
git clone https://github.com/yueyizideweiba/PAIRF.git
cd PAIRF
python pairf/demo.py
```

For model inference, a new CARLA experiment or encoder training, follow the [reproduction guide](pairf/README.md).

| Entry point | What to inspect |
|---|---|
| [Decision replay](pairf/replay_decisions.py) | Re-evaluate three policies on recorded observations with the trained model |
| [Forecasting](pairf/predict) | Training, evaluation, encoder tests and [training history](pairf/examples/axis37_training.json) |
| [Ego controller](pairf/closed/compact.py) | Candidate generation, action screening, response scoring and in-lane checks |
| [Geometry and contact](risk_avoidability/experiments/solver) | Vehicle geometry and sampled path contact kernels |
| [Additional studies](risk_avoidability/revision/决策解析版) | Four-vehicle simulations, accident reconstruction and public planner adapters |
| [Earlier experiments](docs/legacy.md) | Original project layout and four-vehicle quick start |

## Data and license

The animations show scripted scenarios simulated in [CARLA](https://carla.org/). The recorded-trajectory experiments use separately licensed [LevelX](https://levelxdata.com/) data. Obtain the source recordings and maps from their providers. The repository includes small model checkpoints, derived scores and selected simulation logs. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code and third-party terms.
