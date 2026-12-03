# Soccer scenarios and subpolicies

From the repository root, install with `uv sync --locked`. The core uses batched PyTorch tensors and runs on CPU. Isaac Lab is needed for training and checkpoint evaluation.

```sh
uv run python -m pytest source/soccer_eval/tests
uv run python -m subpolicies train midfield --num_envs 16 --iterations 3
uv run python -m subpolicies eval midfield --run "$RUN" --episodes 2
uv run python -m subpolicies view            # every evaluation under wks_logs/subpolicies
uv run python -m soccer_eval report "$EVAL" "$OTHER_EVAL"
```

Training prints the run directory (`RUN`). Evaluation defaults to the highest numbered checkpoint. Select another with `--checkpoint model_0001000.pt`. Each scenario gets the requested number of seeded episodes. Read `eval/<checkpoint>_seed<seed>_n<episodes>/summary.md`. Training and evaluation always run headless. Use `--force` to replace an existing evaluation with the same settings. `view` and `report` accept evaluation, run or any parent directories, several at once.

- **Scenario** — define a `Scenario` like those in `subpolicies/midfield/scenarios.py`. The learner occupies `own[0]`. Missing slots park off-field. Give other robots a `Bot`, `Scripted`, `Checkpoint`, `OneOf(*controls, weights=...)` or `SelfPlay(pool=5, fallback=...)` controller. OneOf draws independently per robot and match at reset. SelfPlay draws from recent checkpoints and supplied partners in training, and uses the evaluated checkpoint in evaluation. `Point` and `Box` use normalized field coordinates. `NearBall` and `NearRobot` use metre radii. Use `angle=(lo, hi)` for a sector in ego-frame radians. Boxes and relative regions accept `min_gap` in metres from the ball and earlier robots. A robot anchor must occur earlier in own-then-opponent roster order.
- **Metric** — add `Metric(name, fn, reduce)` to the policy. Built-in metrics and weighted episode reward sums are automatic. A missing first touch is null and excluded from its summary mean. End-reason means are fractions and the Markdown table gives counts.
- **Policy** — add `subpolicies/<name>/__init__.py` exporting a `POLICY` instance. Supply FastSAC overrides, one reward, optional metrics, a weighted training curriculum, and separately named held-out scenarios. Stage boundaries take effect on subsequent match resets. A stage can end at `until_iteration` or when `until(metric_means)` succeeds at a log interval after `min_iterations` in the stage. Gate means include every episode completed in the interval. Stage indices only advance. Training starts at iteration zero. Set `PolicySpec.team_size` to choose the fixed observation roster (default 3, midfield 5).


Available policies are `midfield` (advance and score), `ball_duel` (contest possession), `defense` (intercept and clear), and `positioning` (get open and receive). Each has separate training and evaluation regions.

For a scripted robot, use e.g. `Scripted(chase, speed=(0.12, 0.30))`. The match samples tuple parameters uniformly at reset and keeps them for the episode. Scalar arguments pass through unchanged. Behaviours use `world.t` for timing.

Use `--device cuda:0` or another available device for training and evaluation. Training accepts `--num_envs N` and `--partners PATH ...`. Each partner path names a compatible .pt file or a run directory containing checkpoints/*.pt. See the [midfield guide](../../subpolicies/midfield/README.md) for the two-round commands.

Training saves the policy package in `policy_src/` and the effective algorithm settings, seed, environment count, Git SHA, and dirty flag in `spec.json`. Training log means are grouped by scenario and cover episodes completed in the interval.

## Adding a reward

At each control step, `snapshot()` in `soccer_eval/isaaclab/env.py` reads the simulator into a batched `World`. A policy has one `Reward(terms, weights)`. `terms(world, memory)` returns a dict of raw tensors with one value per match. Keys in `weights` are reward terms, paid as raw × weight. Other keys are diagnostics, summed per episode under their own name. A weight of 0 disables a term. `memory` is a dict of per-match tensors that survives across steps. The reward function creates its entries, and the adapter zeroes a match's rows when the match resets, so zero must mean "nothing pending". Positions use the ego team's field frame, with the origin at midfield and the opposing goal at +x. In the table, N is the number of matches and T is the number of robot slots per team.

| Field | Shape | Meaning |
|---|---|---|
| `dt`, `t` | scalar, [N] | Control step and time since episode start, in seconds |
| `ball_pos`, `ball_vel` | [N, 2] | Ball position (m) and velocity (m/s), in field x, y |
| `own_pose`, `opp_pose` | [N, T, 3] | Field x, y (m) and yaw (rad). `own_pose[:, 0]` is the learner |
| `own_vel`, `opp_vel` | [N, T, 2] | Robot velocity along field x, y (m/s) |
| `own_active`, `opp_active` | [N, T] | Boolean masks. False marks a parked slot |
| `owner_team`, `owner_robot` | [N] each | Current unambiguous owner. Team 0 is own, 1 is opponent. Robot is the slot within that team. Both are −1 for a loose or contested ball |
| `last_owner_team`, `last_owner_robot` | [N] each | Most recent unambiguous owner, retained while the ball is loose or contested. Both are −1 until first possession |
| `kicked`, `kick_target` | [N], [N, 2] | Executed learner kick this step and its latched target in ego metres |
| `kick_origin`, `kick_opponents` | [N, 2], [N, T, 2] | Ball and opponent positions at the impulse. Read only for kicking matches |
| `timeout` | [N] | This transition reaches the scenario duration |
| `goal`, `ball_in_field` | [N] each | Goal this step (+1 scored, −1 conceded, 0 neither) and whether the ball is inside the field (bool) |
| `field_length`, `field_width`, `goal_width` | [N] each | Full field and goal dimensions (m) |
| `prev` | World or None | Pre-transition snapshot for deltas and events. Its own `prev` is None |

Helpers in `soccer_eval/signals.py` calculate learner–ball distance, goal-distance potential, consecutive-position ball speed, finite-segment arrival chance and possession changes. Isaac supplies kick metadata and timeout on reward/metric transitions. Adapters without kick geometry may omit the optional fields. For example, in `subpolicies/<policy>/rewards.py`:

```python
def terms(world, memory):
    return {
        "close_to_ball": 1 / (1 + signals.ego_ball_distance(world)),
        "goal": signals.goals_for(world),
        "kicks": world.kicked,  # Not weighted: a diagnostic.
    }

REWARD = Reward(terms, {"close_to_ball": 0.1, "goal": 10.0})
```

Weighted terms appear in `summary.md` as `reward/<name>`, in the completed-episode means in `train_log.jsonl`, and in the replay. Diagnostics appear in `summary.md` and `train_log.jsonl` under their own name. Choose diagnostic names distinct from episode metrics and `episode_length_s`. The report reserves the `reward/` and `end_reason/` prefixes. Keep enabled reward terms finite.

## Reading the replay

Evaluation turns each episode into a Rerun layer, `eval/<evaluation>/replay/<scenario>_ep<k>.rrd`, next to the episode JSON, plus `replay/info.rrd` with the pitch lines and the evaluation summary. `view` builds any that are missing, older than their JSON or from an older viewer format; one worker per CPU core.

`view` starts one Rerun data server. Each training run is one dataset, named `<policy> <run>`; each of its evaluations is one row (segment) of that dataset, named after the evaluation folder, e.g. `model_0003000_seed7_n4`; the episodes are layers of that row. The layout of a run is saved next to its evaluations as `<run>/eval/layout.rbl`. Without arguments `view` covers every evaluation under `wks_logs/subpolicies`. It looks for new evaluations every 20 s, so keep one viewer running while you train and evaluate. Registering takes about 2 s per 120 episodes, newest evaluation first. The address is up before that finishes.

Open the short URL printed by `view`, usually `http://<host>:9877/`. It uses the machine's Tailscale name when available, or its hostname. Set `SOCCER_EVAL_HOST` to change the printed name. You can also open the short URL with any hostname or IP address that reaches the server. That page serves Rerun's web viewer itself, gzipped and cacheable, so the browser downloads the ~12 MB viewer once. The viewer connects to the data server (normally port 9876) using the address you entered. Busy ports fall back to free ones. Ctrl+C stops the servers.

The **Sources** panel on the left lists the runs. Open one and click an evaluation row: it loads all episodes of that evaluation and shows the first. Every episode has its own timeline, `<scenario> ep<k>`; switch episodes with the timeline dropdown at the left of the time bar at the bottom. The time bar starts collapsed; the bottom-panel button in the top-right toolbar expands it, and the expanded panel can be dragged taller at its top edge.

The **Rewards** panel lists each term with its weight, its weighted **Step** value at the selected control step (0.08 s) and its **Cumulative** sum since episode start, then the total. Each value has a gauge: right of the centre line is positive. Step gauges use a log scale (three decades below the episode's largest step), cumulative gauges a linear one (the episode's largest absolute sum fills a gauge); all rows share the scale. Terms are ordered by absolute episode total. Below it, the **Cumulative** and **Step** chart tabs show the same values over the episode, one coloured line per term and a grey total.

The pitch has overlays that you can switch on and off, and combine, with the eye icons under **Pitch › overlays** in the **Blueprint** panel:

| Overlay | Shows | At start |
|:--|:--|:-:|
| `kick_target` | orange arrow from the ball to where the learner aimed, from its last strike on | on |
| `ball_path` | the ball's path so far | on |
| `walk_path` | each robot's path so far, in its team colour | off |
| `heat_own` / `heat_opp` | where each team stood during the whole episode (blue own, red opponents) | off |

On the pitch, L marks the learner (white ring), T0… its teammates and O0… the opponents. White arrows show heading; each tag sits behind its robot.

The **Learner turn** chart under the pitch shows, on one timeline, the turn rate the policy requested and the one applied (mean over physics substeps, rad/s). Dots on the applied line mark steps where the automatic kick controller supplied the command. Markers along the top show accepted kick requests; markers along the bottom show strikes and touches (the learner gaining ownership).
