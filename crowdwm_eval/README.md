# CrowdWM on the MetaUrban benchmark

Evaluates the **CrowdWM VLA agent** on [MetaUrban](https://github.com/metadriverse/metaurban)'s
PointNav and SocialNav tasks (SR / SPL / SNS / Cumulative Cost).

The Unity client (`AnchorClientWM.cs`) is ported to Python: capture a 256×128
third-person back view → POST it with the agent state to the CrowdWM inference
server → track the returned ~0.8 s waypoint plan with pure pursuit. **The
inference server is unchanged**, so the same model binary serves both the Unity
deployment and this benchmark.

```
MetaUrban env ──> third-person 256×128 ──> POST /predict ──> waypoint plan
      ▲                                                           │
      └──────────── [steering, throttle] ◀── pure pursuit ◀────────┘
```

## Quick start

```bash
bash setup_wsl.sh     # one-time: clone metaurban, conda env, ORCA, assets
bash run.sh           # run the benchmark
bash status.sh        # watch the run that is happening now
bash merge.sh         # score it
```

`setup_wsl.sh` clones the simulator to `../metaurban-repo` (upstream keeps its
own `.git`, so it is not vendored here — see the root `.gitignore`) and pulls the
~5.5 GB of assets, which needs the password from the
[registration form](https://forms.office.com/r/tFBRFk7u4E).

`run.sh` blocks until the inference server answers a real `/predict`, then runs
both tasks. Useful knobs:

```bash
BODY=robot bash run.sh          # MetaUrban's stock delivery robot body
TASKS=pointnav bash run.sh      # one task
EPISODES=20 bash run.sh         # shorter run
SERVER_HOST=1.2.3.4 bash run.sh # different server
```

A run writes into `logs/`:

| file | contents |
|---|---|
| `<task>_<stamp>.jsonl` | one record per finished episode — **the source of truth** |
| `<task>_<stamp>_w*.log` | per-worker stdout |
| `<task>_<stamp>_c*.json` | per-chunk summaries |
| `video_<stamp>/` | one mp4 per episode |

Records are appended as episodes finish, so a crash costs at most the episode in
flight. `resume_missing.sh` refills gaps left by a dead chunk.

## Layout

| | |
|---|---|
| `run.sh` `status.sh` `merge.sh` | the three commands you actually run |
| `run_benchmark2.sh` | the runner `run.sh` hands off to (workers, chunks, video) |
| `eval_crowdwm.py` | the evaluation loop and metrics |
| `bridge.py` | coordinate frames, camera, state assembly, pure pursuit |
| `wm_client.py` | `/predict` client |
| `merge_episodes.py` | scoring: outlier policy, SR@1000, termination breakdown |
| `resume_missing.sh` | re-run only the seeds a run never recorded |
| `preview.py` | look at the environment without the server running |
| `trace_episode.py` | per-replan trace: plan vs goal vs route vs lateral drift |
| `dump_payload.py` | print the exact multipart payload sent to `/predict` |
| `frame_check.py` `route_survey.py` `sweep_goal.py` `smoke_test.py` | diagnostics |
| `dev/` | one-off scripts from debugging sessions, kept for reference |
| `unity_scripts/` | the original C# client, for comparison |

## Harness settings, and why

Each of these was chosen by measurement. The story matters because most of them
were fixing the *harness*, not the policy — the first runs scored SR 0.07 and
that was almost entirely our fault, not the model's.

| setting | why |
|---|---|
| `--goal-mode waypoint --goal-lookahead 12` | A distant goal points straight across the sidewalk; the policy follows it faithfully and leaves the corridor. Measured monotone: goal 5 m → 0% out-of-road, 20 m → 33%, final destination → 50%. |
| `--replan-period 4` | A fresh plan every 0.4 s instead of 0.8 s. Only the first half of each plan is ever used, which is what keeps the agent on a 5 m sidewalk. |
| `--server-fps 25` | The reply is 19 rows of 0.12 m. At 25 fps (AnchorClientWM's own playback rate) that is 3.0 m/s; at 10 fps it is walking pace. A controlled sweep put 25 at 2.2× the route completion of 10, with the same 0% out-of-road. |
| `--max-speed 4.0` | The policy asks for 3.03 m/s; the old 2.5 cap was clipping it. 4.0 never binds and stays under the robot's own 5.56 m/s. |
| `--bootstrap-speed 1.2` | The policy infers heading from velocity, and a spawned agent is stationary. Without this the first plan came back 64° off the agent's actual heading. Mirrors AnchorClientWM's `seedSelfVelocityFromRigidbody`. |
| `--horizon 0` | No step limit. With the limit on, 58% of PointNav and 55% of SocialNav episodes ended on `max_step` — the limit, not the policy, was the binding failure mode. |
| `--stall-steps 600` | Replaces it with a progress check, so a wedged agent ends instead of burning ten minutes of wall clock. |
| `--cc-limit 10 --cc-retries 1` | A robot wedged against scenery accrues one cost unit per *step*; one such episode scored CC 570 against a median of 1. |
| `--ego-width/length/height` | See below. |

### Coordinate frames

MetaUrban is right-handed (+x forward, +y left); CrowdWM is Unity's left-handed
(+z forward, +x right). The default `unity` mapping lines the axes up:

```
model_x = -world_y      model_z = world_x
```

Only **mirroring** matters, and it cannot be measured: state and output share a
frame, so any rotation or reflection is self-consistent and goal-seeking looks
identical under all eight candidate mappings (`frame_check.py` confirms the
ranking flips seed to seed). What breaks a mirror is the *image* — the
third-person view is not mirrored, so a flipped state frame would put an
obstacle on the right in pixels and on the left in the state. Hence: preserve
chirality, and `unity` is the mapping that also keeps the axes aligned.

### Ego body

The benchmark's ego is a delivery robot: a **1.0 × 1.5 m** box. CrowdWM was
trained as a pedestrian, roughly a **0.44 × 0.44 m** footprint (radius ≈ 0.22 m;
MetaUrban's own pedestrians are `RADIUS = 0.35` cylinders). Since CC counts one
unit per contact, the robot body inflates it for reasons unrelated to the
policy's avoidance behaviour.

`BODY=human` swaps the collision shape only — wheelbase, tyres, mass and engine
force stay the robot's, and BulletVehicle wheels are ground raycasts that never
touch scenery, so driving behaviour is unchanged and the contact volume is the
only variable that moves. Verified at the physics body, not the flag:

```
stock robot   half-extents (0.500, 0.750, 0.450) -> 1.00 × 1.50 m
human body    half-extents (0.220, 0.220, 0.850) -> 0.44 × 0.44 m
```

## Reading the numbers

`merge.sh` prints several rows because they answer different questions.

- **`scored`** — the headline, after rejecting outliers.
- **`scored, excl. degenerate`** — see below.
- **`@1000 steps`** — the same episodes re-scored as if the run had used
  MetaUrban's step limit. The published baselines used `horizon=1000`, so this
  is the row that is comparable on the time axis.
- **`(unfiltered, for reference)`** — every episode, nothing rejected, so the
  effect of the rejection policy is visible rather than assumed.

### Degenerate routes

Roughly 10–20% of scenarios generate a reference trajectory **under 2 m**, and
MetaUrban scores those as an instant success on step 0:

```python
# sidewalk_static_env.py
if route_completion > 0.95 or vehicle.navigation.reference_trajectory.length < 2:
    return True
```

Measured, they are all 0.1 m long, all end after 1 step, all count as successes.
Not a borderline case — a separate population. `route_survey.py` lists them per
seed.

### Things that make a run non-comparable

Three settings in the current default deviate from the protocol the published
baselines were scored under. They are all defensible as *capability* numbers;
none of them belongs in a table next to the paper's without a footnote.

1. **`--no-out-of-road-done`** disables the out-of-road termination, which in
   this env is the whole of "left the sidewalk" (`|lateral| > max_lateral_dist`).
   With it on, 29–43% of episodes end that way.
2. **Jam rejection** drops episodes where the robot wedged against scenery. A
   robot that drove into geometry is a policy failure; the real problem is CC
   integrating per step, which is better fixed by capping CC than by discarding
   the episode.
3. **`--horizon 0`** removes the step limit (the `@1000` row restores it).

For a directly comparable run: `BODY=robot`, drop `--no-out-of-road-done`, and
report the `@1000` row.

## Results

Run `20260727_170315` — robot body, 100 episodes per task, degenerates included,
no step limit, nothing rejected:

| task | SR | SPL | SNS | CC |
|---|---|---|---|---|
| PointNav | 0.540 | 0.508 | — | 1.61 |
| SocialNav | 0.350 | — | 0.972 | 3.58 |

Against the paper's **Unseen** (zero-shot) column:

| method | PointNav SR/SPL/Cost | SocialNav SR/SNS/Cost |
|---|---|---|
| **CrowdWM** | **0.540 / 0.508 / 1.61** | **0.350 / 0.972 / 3.58** |
| PPO | 0.49 / 0.45 / 0.78 | 0.24 / 0.57 / 0.51 |
| PPO-Lag | 0.60 / 0.57 / 0.53 | 0.08 / 0.47 / 0.50 |
| PPO-ET | 0.53 / 0.49 / 0.65 | 0.02 / 0.50 / 0.62 |
| IQL | 0.30 / 0.27 / 0.63 | 0.27 / 0.62 / 3.05 |
| TD3+BC | 0.20 / 0.20 / 1.16 | 0.32 / 0.64 / 1.53 |
| BC | 0.32 / 0.26 / 1.15 | 0.18 / 0.54 / 0.58 |
| GAIL | 0.40 / 0.32 / 1.46 | 0.28 / 0.61 / 0.67 |

Zero-shot is the fair column, and arguably generous to the baselines: theirs are
trained on MetaUrban-12K and moved to unseen scenes, whereas CrowdWM never saw
MetaUrban at all — it was trained in Unity and dropped into a different
simulator. Read the deviations above before quoting these.

## Environment

Linux (MetaUrban's RL and eval paths are only tested there; WSL2 Ubuntu-22.04
works). `setup_wsl.sh` needs no sudo — `cmake` comes from conda. Assets require a
one-time [registration](https://forms.office.com/r/tFBRFk7u4E) for the password.

Two things bite on first contact:

- **Run from the repo root.** `metaurban/constants.py` resolves the pedestrian
  assets relative to the *current working directory*, at import time. Anywhere
  else and every scene spawns zero pedestrians, or dies in `random.randint(0, -1)`.
  `eval_crowdwm.py` chdirs before importing metaurban and resolves your output
  paths against where you actually invoked it.
- **Memory.** MetaUrban grows per episode; a 100-episode process was OOM-killed
  at episode 34. Hence one process per chunk, and `store_map=False`.
