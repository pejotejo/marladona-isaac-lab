# soccer_eval — design

Small, simulator-independent toolkit to **define scenarios, rewards and metrics in plain
Python**, train subpolicies on them, evaluate checkpoints, and **watch/read the results**.

Guiding rules: simple data shapes, plain functions, no class hierarchies, no plugin
registries, no config DSL. If 50 lines do it, don't write 500.

## Layout

```
source/soccer_eval/                 # installable package (editable uv path dependency)
  pyproject.toml
  DESIGN.md  README.md
  soccer_eval/
    world.py        # World: one batched snapshot of the game (torch tensors) + mirrored()
    signals.py      # small pure functions World -> Tensor[N] (has_ball, possession_lost, ...)
    spawn.py        # Place regions (Point, Box, NearBall, ...) + sampling
    scenario.py     # Scenario / Robot dataclasses, controller specs
    behaviors.py    # scripted robot behaviours: World -> Command (pure torch)
    rewards.py      # Reward(terms, weights): one reward per policy
    metrics.py      # Metric(name, fn, reduce) + DEFAULT_METRICS
    tracker.py      # EpisodeTracker: per-env accumulation of metrics, reward and diagnostic sums -> episode records
    record.py       # episode JSON writer/reader, summary.json + summary.md
    viewer.py       # episode JSON -> one rerun recording per episode; datasets on a rerun data server
    serve.py        # short URL on :9877, serves the rerun web viewer gzipped + cacheable, points it at the data server
    __main__.py     # CLI without simulator: `view`, `report`
    isaaclab/       # THE ONLY place importing isaaclab / isaaclab_marl / rsl_marl
      env.py        # build env cfg, spawn injection, reward/termination injection, World extraction
      control.py    # controller dispatch (learner, bot, scripted, checkpoint, idle) -> 7-dim actions
      train.py      # FastSAC training loop wiring, run dir, train_log.jsonl
      evaluate.py   # evaluation runner -> episodes + summary + replay/
  tests/            # CPU-only tests of the pure core (no Isaac Sim)

subpolicies/                         # repo root: everything policy-specific
  __main__.py      # `uv run python -m subpolicies train|eval <policy> ...`
  common.py        # shared FastSAC defaults
  midfield/  ball_duel/  defense/  positioning/
     __init__.py   # POLICY = PolicySpec(...)
     rewards.py    # REWARD = Reward(terms, WEIGHTS)
     scenarios.py  # TRAIN = Curriculum(...), EVAL = [Scenario(...), ...]
```

The core (`soccer_eval/*` except `soccer_eval/isaaclab/`) imports only stdlib, numpy and torch.
That is what makes it reusable with another simulator: write another adapter that produces
`World` objects and applies spawns/actions.

## Frames and units

* All core code works in the **ego frame**: field centre is origin, the ego team attacks **+x**,
  units are metres / seconds / radians. The adapter converts from simulator frames
  (blue attacks −x in isaaclab_marl) so reward code never mirrors anything.
* Spawn regions use **field-normalised coordinates** `x, y ∈ [-1, 1]` (x = −1 own goal line,
  +1 opponent goal line) so scenarios survive field-size changes. `NearBall`/`NearRobot` regions
  are in metres relative to the anchor, with optional ego-frame angle bounds in radians. Boxes and relative regions can require a minimum gap in metres from the ball and all previously placed robots.

## Data shapes

```python
@dataclass
class World:                       # N = number of envs, T = robots per team
    dt: float
    t: Tensor            # [N] seconds since episode start
    ball_pos: Tensor     # [N,2]
    ball_vel: Tensor     # [N,2]
    own_pose: Tensor     # [N,T,3] x, y, yaw ; own_pose[:,0] is the ego/learner robot
    own_vel: Tensor      # [N,T,2]
    opp_pose: Tensor     # [N,T,3]
    opp_vel: Tensor      # [N,T,2]
    own_active: Tensor   # [N,T] bool (False = parked/idle robot)
    opp_active: Tensor   # [N,T] bool
    owner_team: Tensor   # [N] int  -1 none, 0 own, 1 opp
    owner_robot: Tensor  # [N] int  index inside owner team, -1 none
    last_owner_team: Tensor   # [N] most recent unambiguous owner team, -1 if none yet
    last_owner_robot: Tensor  # [N] corresponding robot slot
    goal: Tensor         # [N] int  +1 own team scored this step, -1 conceded, 0 none
    kicked: Tensor        # [N] true only when the learner executed a kick this step
    kick_target: Tensor   # [N,2] latched target, ego metres
    kick_origin: Tensor   # [N,2] ball position when impulse was applied
    kick_opponents: Tensor # [N,T,2] defender positions at that substep
    timeout: Tensor       # [N] reached scenario duration
    ball_in_field: Tensor  # [N] bool
    field_length: Tensor # [N]
    field_width: Tensor  # [N]
    goal_width: Tensor   # [N]
    prev: World | None   # previous step (its .prev is None) -> events/deltas

    def mirrored(self) -> World: ...   # opponent's view: swap own/opp, rotate by pi
```

Isaac fills the kick fields on terminal/pre-reset transitions. Their geometry matters only for rows with `kicked` true. Mirroring rotates the original learner's event geometry. Synthetic/adaptor snapshots can omit the event fields. The core provides `goal_progress(ball, field_length)`, `estimated_ball_speed(world)` and `arrival_chance(ball, target, opp_pos, opp_active, ball_speed, cfg)`. The lane model uses finite-segment geometry and active masks.

Signals and metrics are `fn(world) -> Tensor[N]` (float or bool). A policy's reward is one
function, because its terms may share state:

```python
Reward(terms: Callable[[World, dict], dict[str, Tensor]], weights: dict[str, float])
Metric(name: str, fn: Callable[[World], Tensor], reduce: "sum"|"mean"|"max"|"min"|"last"|"any",
       description: str = "")
```

`terms(world, memory)` returns raw per-match tensors. `Reward.__call__` returns
two dictionaries of float tensors, one for weighted terms and one for diagnostics.
`memory` is a plain dict of per-match tensors owned by the adapter (`MatchScenarios.memory`). The
reward creates entries lazily; a match reset zeroes its rows, so zero means "nothing pending".
That is the only reward state. Isaac gets one reward term per weight key, all read from one
`terms` call per step (`MatchScenarios.capture`). A zero weight produces zeros even for a nonfinite raw value. Diagnostics retain their pre-reset values and must use distinct names from metrics and `episode_length_s`. The `reward/` and `end_reason/` prefixes belong to the report.

Every evaluation automatically reports, per scenario: `DEFAULT_METRICS` + each policy metric +
each reward term's episode sum (`reward/<name>`) + each diagnostic's episode sum + episode length
+ end reason counts.

Starting default metrics (extend freely): goals_for, goals_against, possession_team (fraction),
possession_ego (fraction), ball_gains, ball_losses, ball_progress_m (ball x last − first),
ball_out, time_to_first_touch_s, mean_ego_ball_dist_m.

## Scenarios

```python
@dataclass
class Robot:
    place: Place                    # where it spawns
    yaw: tuple[float,float] | str = "face_ball"
    control: Control = LEARNER      # LEARNER | Bot("player"|"keeper") | Scripted(fn, **params)
                                    # | Checkpoint(path) | IDLE (parked off-field, zero action)

@dataclass
class Scenario:
    name: str
    ball: Place
    own: list[Robot]                # own[0] must be the learner; missing slots -> IDLE
    opp: list[Robot]
    ball_speed: tuple[float,float] = (0.0, 0.0)          # m/s range, sampled
    ball_heading: tuple[float,float] = (-pi, pi)          # rad range, ego frame
    duration_s: float = 20.0
    end_on: tuple[str, ...] = ("goal", "ball_out")   # also "possession_lost", "possession_gained"
```

Training samples spawns uniformly inside each region; evaluation samples its **own, different**
scenarios with a fixed seed so results are reproducible. `PolicySpec` validation refuses eval
scenario names that also appear in training.

Scripted behaviours (`behaviors.py`) are pure functions returning a `Command` (move target /
facing / max speed / optional kick target+strength). The adapter turns commands into the
simulator's 7-dim action. Opponent behaviours receive `world.mirrored()` so they also "attack +x".
The callable is `fn(world, index, **params)`, where `index` selects the controlled
robot in `world.own_pose`. Move and kick targets use metres, facing uses radians,
and maximum speed uses metres per second. Tuple parameters are sampled per environment at reset. Scalars remain scalars. Kicks require an explicit request. Repeated attempts require rising edges. The default kick strength is 1.0.

## Policy definition (subpolicies/<name>/__init__.py)

```python
POLICY = PolicySpec(
    name="midfield",
    algorithm=FastSAC(overrides={"num_learning_iterations": 20000}),   # only fast_sac for now
    reward=REWARD,
    metrics=[...],                          # policy specific extras
    train=Curriculum([Stage(scenarios={open_play: 0.7, pressured: 0.3})]),  # 1 stage = no curriculum
    eval=[...],
    field_level=(3, 3),
    num_envs=1024,
    team_size=5,    # defaults to 3; maximum 5
)
```

`Curriculum` holds ordered stages. `Stage(scenarios, until_iteration=None, until=None, min_iterations=0)` can advance at an absolute iteration or on a performance predicate. The minimum applies to time spent in the current stage. Training evaluates the predicate at log intervals with completions, pooling individual completed episodes across scenarios. It advances at most one stage per step. The log records previous and new stage indices. Training always starts a fresh curriculum.

The stage boundary selects the distribution for the next reset. A match already
in progress finishes its sampled scenario. Training log means use only episodes completed in the interval. An interval
without completions has empty means.
Evaluation resets each scenario once with `--seed` and samples its episodes as a batch. Episode k is the first episode in environment k.
The first-touch metric is null for episodes without learner possession. Its
summary sample size counts only episodes with a touch. End reason entries are
binary indicators per episode; the Markdown table also shows their counts.

Isaac Lab normally recovers a ball at the border during physics substeps.
Scenario runs defer recovery until the next control step so the reward and
recorder see the crossing. Idle robots retain real parked poses in FastSAC's
fixed-size observation and have a false World active mask.

At reset, `OneOf(*controls, weights=None)` resolves each robot's controller independently. Scripted tuple parameters persist for the episode. `wander` hashes a sampled seed and time period into a waypoint and can notice a nearby ball.

`SelfPlay(pool=5, fallback=...)` chooses from the most recent numbered checkpoints in the current run plus compatible partner checkpoints. Run directories contribute all checkpoints/*.pt. The adapter refreshes both current-run and partner directories on self-play draws at most every 250 steps. A running match retains its choice. The actor cache holds at most 32 paths. Evaluation uses the evaluated deterministic actor for self-play. Checkpoint controllers consume the selected robot's team-relative observations on either side. An empty training pool falls back to greedy chase by default.

Evaluation writes directly to a directory named for the checkpoint, seed, and episode count. Repeating the same evaluation requires `--force`. Markdown reports show a table per scenario, with runs in columns.

## Outputs (readable by humans and by Claude)

```
wks_logs/subpolicies/<policy>/<YYYY-mm-dd_HH-MM-SS>[_tag]/
  policy_src/           # copy of the policy package
  spec.json             # policy name, seed, environment count, algorithm config, git SHA and dirty flag
  train_log.jsonl       # 1 line / log interval: iteration, stage, means of episode metrics, weighted rewards and diagnostics
  checkpoints/model_<iter>.pt
  eval/<checkpoint-stem>_seed<seed>_n<episodes>/
    summary.json        # {scenario: {metric: {mean, std, n}}}
    summary.md          # same, as markdown tables (first thing to read)
    episodes/<scenario>/<k>.json   # replay frames, schema below
    replay/<scenario>_ep<k>.rrd  # one rerun recording per episode: `rerun replay/duel_ep0.rrd`
    replay/layout.rbl   # viewer layout, the dataset's default blueprint
```

Episode JSON (`schema: "soccer_eval.episode/1"`, columnar, ego frame, rounded to 3 decimals):

```json
{
  "schema": "soccer_eval.episode/1",
  "policy": "midfield", "checkpoint": "model_20000", "scenario": "eval_wide", "episode": 0, "seed": 7,
  "dt": 0.08, "end_reason": "goal",
  "field": {"length": 5.4, "width": 3.6, "goal_width": 1.44},
  "robots": [{"team": "own", "index": 0, "control": "learner"}, {"team": "opp", "index": 0, "control": "bot:keeper"}],
  "reward_weights": {"progress": 2.0, "goal": 100.0},
  "frames": {
    "t": [0.0, 0.08],
    "ball": [[0.1, 0.0], [0.12, 0.0]],
    "robots": [[[x, y, yaw], ...per robot], ...per frame],
    "owner": [-1, 0],                       # index into "robots", -1 none
    "reward": {"progress": [0.0, 0.03], "goal": [0, 0]},   # weighted per-step values
    "events": [{"t": 3.2, "type": "possession_lost"}, {"t": 3.2, "type": "kicks", "value": 1},   # events + nonzero reward diagnostics
               {"t": 3.2, "type": "kick_target", "origin": [0.4, 0.1], "target": [2.7, 0.3]}],   # learner strike: ball and aim
    "trace": {"turn_requested": [...], "turn_applied": [...],   # learner turn command, rad/s; applied = mean over substeps
              "kick_control": [...], "kick_request": [...], "strike": [...], "touch": [...]}   # 0/1 per frame
  },
  "metrics": {"goals_for": 1, "possession_ego": 0.41}
}
```

## CLI

```
uv run python -m subpolicies train midfield [--num_envs N] [--iterations K] [--tag x] [--device cuda:0] [--partners PATH ...]
uv run python -m subpolicies eval  midfield --run <run dir> [--checkpoint model_5000.pt] [--episodes 20] [--device cuda:0]
uv run python -m soccer_eval view   <dir>...         # serve all evaluations below the dirs in rerun
uv run python -m soccer_eval report <eval dir>...    # markdown comparison table to stdout
```

## Viewer

We do not build a custom UI. [rerun](https://rerun.io) (`rerun-sdk`) shows the replays. `view`
runs a Rerun data server (`rerun server`): one dataset per evaluation, one segment per episode
(segment id = recording id, unique across evaluations because the viewer's page API finds
recordings by that id alone). `serve.py` serves Rerun's web page with a small script added:
clicking a dataset in Sources puts `.../entry/<id>` into the page URL, and the script then opens
every segment of it through the page's `add_receiver`, so the episodes are listed below the
evaluation, and shows the first once all have loaded.
The pitch is a 2D view (field lines, goals, robots with heading, ball + trail, owner) with
toggleable overlays (kick target, ball and walk paths, closest-robot map as a segmentation
image). The Rewards tabs (Step, Cumulative) each hold a bar chart of the terms at the time
cursor and the same values as lines. Rerun's tensor batch holds one tensor, so the bars are
written as an Arrow column built directly (`_Tensors`); a one-value tensor is not 1-D to a bar
chart, so each bar has zero-width partners, and the total's partners pin the value axis.
Numbers for comparing checkpoints live in `summary.md` / `report`.
