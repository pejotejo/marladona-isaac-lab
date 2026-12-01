# Soccer scenarios and subpolicies

From the repository root, install with `uv sync --locked`. The core uses batched PyTorch tensors and runs on CPU. Isaac Lab is needed for training and checkpoint evaluation.

```sh
uv run python -m pytest source/soccer_eval/tests
uv run python -m subpolicies train midfield --num_envs 16 --iterations 3
uv run python -m subpolicies eval midfield --run "$RUN" --episodes 2
uv run python -m subpolicies view "$EVAL"
uv run python -m soccer_eval report "$EVAL" "$OTHER_EVAL"
```

Training prints the run directory (`RUN`). Evaluation defaults to the highest numbered checkpoint. Select another with `--checkpoint model_0001000.pt`. Each scenario gets the requested number of seeded episodes. Read `eval/<checkpoint>_seed<seed>_n<episodes>/summary.md`. Training and evaluation always run headless. `view` builds `replay.rrd` and serves Rerun's web viewer on ports 9090 (page) and 9876 (data); it prints a URL for this machine's hostname. Set `SOCCER_EVAL_HOST` to the Tailscale name or IP if the hostname does not resolve from your laptop. Use `--force` to replace an existing evaluation with the same settings. Both `view` and `report` accept multiple evaluation directories.

- **Scenario** — define a `Scenario` like those in `subpolicies/midfield/scenarios.py`. The learner occupies `own[0]`. Missing slots park off-field. Give other robots a `Bot`, `Scripted`, or `Checkpoint` controller. `Point` and `Box` use normalized field coordinates. `NearBall` and `NearRobot` use metre radii. Use `angle=(lo, hi)` for a sector in ego-frame radians. Boxes and relative regions accept `min_gap` in metres from the ball and earlier robots. A robot anchor must occur earlier in own-then-opponent roster order.
- **Reward** — write a function from `World` to one value per match. Add `Reward(name, fn, weight)` to the policy. Weights apply per transition. `owner_team` measures current control. Possession gains and losses require a change between known teams, including across loose-ball frames. Positive x always points towards the opposing goal.
- **Metric** — add `Metric(name, fn, reduce)` to the policy. Built-in metrics and weighted episode reward sums are automatic. A missing first touch is null and excluded from its summary mean. End-reason means are fractions and the Markdown table gives counts.
- **Policy** — add `subpolicies/<name>/__init__.py` exporting a `POLICY` instance. Supply FastSAC overrides, rewards, optional metrics, a weighted training curriculum, and separately named held-out scenarios. Stage boundaries take effect on subsequent match resets. Training starts at iteration zero. Curriculum resume is unsupported.


Available policies are `midfield` (advance and score), `ball_duel` (contest possession), `defense` (intercept and clear), and `positioning` (get open and receive). Each has separate training and evaluation regions.

For a scripted robot, use e.g. `Scripted(chase, speed=(0.12, 0.30))`. The match samples tuple parameters uniformly at reset and keeps them for the episode. Scalar arguments pass through unchanged. Behaviours use `world.t` for timing.

Training saves the policy package in `policy_src/` and the effective algorithm settings, seed, environment count, Git SHA, and dirty flag in `spec.json`. Training log means are grouped by scenario and cover episodes completed in the interval.
