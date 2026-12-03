# Midfield

The learner attacks +x. Positions and distances are field-centred metres. Every run uses field level (3, 3) and five physical slots per team. Missing robots park off-field and have false active masks. Actors see the same observation shape throughout both rounds.

Robot centres may walk up to 25 cm past the painted lines. At that limit, outward walking commands are dropped, while movement along the line or back in stays. This applies to policy and automatic kick movement alike (`FIELD_MARGIN` in `soccer_eval/isaaclab/env.py`).

## What earns reward

In `rewards.py`, `terms(world, memory)` lists each reward term on its own line. The functions below compute those terms, with `pass_reward` also returning kick diagnostics. `MidfieldConfig` holds the weights and tuning constants.

```text
r = 10 × goal + 10 × conceded + 1 × progress + 1 × situation + 1 × pass
```

| Term | Raw value per step |
|---|---|
| goal | 1 when we score |
| conceded | −1 when the opponent scores |
| progress | P(ball now) − P(ball before). P is minus the distance from the ball to the opponent goal centre. It telescopes: forward and back nets 0. |
| situation | d(ball now, learner before) − d(ball now, learner now). Only the learner counts. |
| pass | Settles a learner kick once, on top of progress |

Situation measures both distances to the ball's current position, so only the learner's movement counts. Approaching the ball earns reward, moving away costs reward, and keeping the same distance (turning, or dribbling with the ball) earns 0. A teammate closing in earns the learner nothing, and opponents do not enter. Distances are uncapped. If the learner is inactive in either snapshot, the term is 0.

Progress pays the ball's movement during a pass as it happens, so it is counted once. The pass term only adds what progress has not paid. With credited = P(ball now) − P(kick origin), the progress already paid for this kick:

The kick is tracked while the ball rolls, until the next touch, a stop, out, a goal or timeout. A touch means ownership (one side within 0.25 m of the ball). Once a teammate owns the ball, the rest belongs to the next play.

- kept (a teammate owns it, the learner owns it again after the ball left it, the ball rests below 0.04 m/s, goal, or the learner kicks again): 0
- intercepted or out: c_loss − credited, so progress + pass = c_loss = −2. If progress paid +1, the pass term pays −3.
- timeout mid-pass: `p × credited + (1 − p) × c_loss − credited`

A kick that is intercepted, goes out or times out on its own step settles on that step. A kick that scores on its own step pays 0. A new learner kick closes the tracked kick at its origin, with 0. A match reset clears `memory`.

p is the lane-clearance chance saved when the robot strikes the ball (logged as `p_at_kick`), and only timeouts use it. It is the chance that every active opponent misses the segment from the ball to the target. Each opponent's stop chance is a Gaussian in its distance to the segment, with width sigma0 + width_k × opp_max_speed × travel time (0.12 m, 1, 0.35 m/s). Travel time is the distance along the segment divided by the ball speed from consecutive positions, at least 0.10 m/s. Opponent velocity and facing are ignored.

Diagnostics, summed per episode: `kicks`, `passes_kept` (kept, without re-kicks), `passes_intercepted`, `passes_out`, `intercepted_on_kick` (lost to an opponent on the kick step) and `p_at_kick`. Mean p per kick is `p_at_kick / kicks` when kicks is positive. Evaluation replays also record every nonzero diagnostic per step in the episode JSON under `frames.events`, with its value.

## Curriculum

Each match lasts up to 30 s and ends on a goal or ball exit. Training samples the ball across the own half and midfield, the learner nearby with random yaw, and additional robots over broad, separated spawn regions. Every 100 iterations the gate uses mean goals scored per completed episode over the whole interval. Each gated stage lasts at least 500 iterations. The iteration caps keep a stage the policy cannot pass from using the whole 30,000-iteration budget. The next reset uses the new stage.

| Stage | Teammates | Opponents | Advance at goals per episode | Or at iteration |
|---|---|---|---|---|
| S0 | 0 | 0 | ≥ 0.7 | 5,000 |
| S1 | 0 | 1 | ≥ 0.4 | 12,000 |
| S2 | 0 | 1–3, counts equally likely | ≥ 0.3 | 18,000 |
| S3 | 1–2 | 1–3, all 6 roster pairs equally likely | Final | — |

Training stays at most 3v3. Evaluation still goes up to 5v5 (teammates, opponents): 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5.

Opponents independently sample chase (training speed uniform in 0.15–0.35 m/s; robots walk at most 0.35 m/s, so a full-speed chaser is as fast as the learner), wander, simulator player bot or self-play with equal probability per episode. Teammates sample self-play (85%) or wander (15%). Wander follows seeded waypoints and chases a nearby ball. Self-play samples the five latest checkpoints of this run, of each partner run directory, and every partner file given directly. It refreshes current-run and partner directories on reset draws at most every 250 steps. It falls back to chase until a checkpoint exists. FastSAC saves every 1,000 iterations and at the end of training.

Held-out matches use a wide starting region and a learner facing the ball. The six (teammates, opponents) rosters are (0,0), (0,1), (0,3), (0,5), (2,3) and (4,5). Opponent slots cycle through chase, fixed-seed wander and the player bot. Self-play teammates run the evaluated checkpoint deterministically.

## Run

```sh
# Round 1
uv run python -m subpolicies train midfield --device cuda:0 --tag round1

# Round 2. Set ROUND1 to the run directory printed above.
uv run python -m subpolicies train midfield --device cuda:1 --tag round2 --partners "$ROUND1"

uv run python -m subpolicies eval midfield --run "$ROUND1" --device cuda:0 --episodes 20
```

Round 2 starts a fresh learner and curriculum. Round 1 checkpoints become available to partners at the first self-play draw in S1. Both training commands accept `--num_envs` and `--iterations`. Choose a device present on the host. A partner file must use the same actor observation and action shapes.

On ARM hosts (DGX Spark / GB10) Isaac Sim needs `export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1`, and `psutil` builds from source (install `gcc python3-dev`).

## Findings: round6, learner-only credit and 25 cm field margin (2026-12-03)

Run `2026-12-03_13-22-56_round6`, trained on one RTX 3090. Settings were otherwise as in round5: 10,000 iterations, at most 3v3, 1024 envs, unchanged weights. Partners were round4 at 3k/15k/30k, round5 at 6k/10k, round3 at 2k, round2 at 30k and round1b at 2k. The stage gates opened at 1,600, 2,400 and 3,100. In stage 3, training reached 0.35–0.43 goals per episode, against 0.22 for round4 and 0.08 for round5. Evaluation used 20 episodes per lineup and 30 s; lineups are teammates,opponents.

| Checkpoint | goals for: 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5 | conceded | ball progress m | kicks | intercepted | pass reward |
|---|---|---|---|---|---|---|
| 3k | 0.70 / 0.30 / 0 / 0 / 0 / 0 | 0–0.2 | −0.80 to 3.68 | 0–4.5 | 0–1.65 | 0 to −3.8 |
| 6k | 0.70 / 0.95 / 0.05 / 0.05 / 0.10 / 0 | 0–0.1 | 0 to 3.71 | 0.55–4.35 | 0–1.6 | 0 to −3.9 |
| 10k | 0 / 0.65 / 0.20 / 0.20 / 0.50 / 0.15 | 0–0.1 | 1.58 to 3.62 | 2.35–8.95 | 0–2.4 | 0 to −5.9 |

- With opponents, 10k is the best checkpoint so far: it scores in every lineup with opponents, including 0.50 in 2,3 and 0.15 in 4,5. It concedes at most 0.1 per episode.
- On the empty field, 10k scores nothing. It brings the ball within 0.1–0.3 m of the goal line and stops short until time runs out; the 6k checkpoint still scores there 0.70 per episode.
- The situation reward is +3 to +4 per episode in almost every lineup. With opponents, the pass reward is −1.8 to −5.9, about 0.75–2.4 interceptions per episode.
- Field margin: no robot exceeded 0.25 m past a line in the smoke replays (max 0.246 m).
- Replays now carry the learner turn trace.

## Findings: round5, own-approach situation and progress-net passes (2026-12-03)

Run `2026-12-03_11-47-40_round5`: 10,000 iterations, at most 3v3, 1024 envs. The partners were round4 at 3k/15k/30k, round3 at 2k, round2 at 30k and round1b at 2k. The stage gates opened at 500, 1,200 and 1,700. Evaluation used 20 episodes per lineup, 30 s, with a full-speed chaser. Lineups are teammates,opponents.

| Checkpoint | goals for: 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5 | conceded | ball progress m | kicks | intercepted | pass reward | situation reward |
|---|---|---|---|---|---|---|---|
| 3k | 0 / 0 / 0 / 0 / 0 / 0 | 0–0.25 | −0.81 to 1.28 | 0–1.2 | 0–0.65 | 0 to −1.6 | −1.1 to 2.4 |
| 6k | 0 / 0.10 / 0 / 0 / 0 / 0 | 0–0.15 | 0.81 to 3.09 | 1.6–4.1 | 0–1.45 | 0 to −3.2 | 1.7 to 3.7 |
| 10k | 0 / 0.05 / 0.05 / 0 / 0 / 0 | 0–0.1 | 1.37 to 2.80 | 1.0–4.4 | 0–1.7 | 0 to −3.8 | −0.9 to 4.1 |

- Scoring collapsed. The empty field gets no goals, against 1.00 for round4 at 3k. The ball still moves 1.4–2.8 m forward and few goals are conceded.
- Kick-step interceptions are rare: 0–0.2 per episode.
- The situation term is +2.3 to +4.1 per episode with opponents. It pays only for our own approach, but it measures toward the ball's current position. Over an episode it adds up every step in which the ball moved away from our nearest player, minus the net change in distance. Kicking the ball ahead and chasing it therefore earns situation reward for each metre the ball travels. Check the replays for kick-and-chase.

## Findings: round4, counterfactual situation and outcome-paid passes (2026-12-03)

One run, 30,000 iterations, training at most 3v3. Teammates and opponents sample older policies: round3 checkpoints 2000/5000/10000/20000/30000, round2 4000/30000, round1b 2000, plus this run's five newest checkpoints. Gates passed at iterations 1,300, 2,500 and 3,200. Evaluation as before: 20 episodes per held-out lineup (teammates, opponents) up to 4,5, 30 s, full-speed chaser.

| Checkpoint | Goals for: 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5 | Goals against, mean of lineups with opponents | Ball progress m |
|---|---|---|---|
| round3 2000 (previous best) | 0.80 / 0.85 / 0 / 0 / 0.05 / 0 | 0.10 | 3.69 / 3.65 / 0.77 / −0.03 / 1.30 / 1.07 |
| round4 3000 (S2) | **1.00** / 0.80 / 0 / 0 / 0 / 0 | 0.09 | 3.76 / 3.09 / 0.48 / −0.17 / 1.17 / 1.32 |
| round4 15000 | 0.25 / 0.05 / 0.05 / 0 / 0 / 0 | 0.09 | 3.55 / 3.21 / 1.31 / 1.10 / 1.20 / 0.96 |
| round4 30000 | 0.35 / 0.30 / 0.10 / 0 / 0.10 / 0.05 | **0.01** | 3.48 / 3.27 / 1.38 / 1.49 / **2.17 / 2.09** |

1. **Less forgetting.** The final checkpoint still scores on the empty field and against one opponent, and it scores in four of six lineups. Round3's final checkpoint scored nowhere. In training, S3 (up to 3v3) reached 0.22 goals per episode, against 0.01 for round3.
2. **Crowded fields improved.** The final checkpoint moves the ball 1.4–2.2 m forward against 3–5 opponents (round3: −0.03 to 1.3 m) and concedes almost nothing (0.01 per episode).
3. **Situation is now positive with opponents** (+1 to +2.5 per episode; about −0.4 on the empty field). The own part telescopes, so this comes from the opponent part: the ball moving away from where opponents stood. Check in replays whether this is real escaping or a systematic bias, for example from opponents walking toward the ball.
4. **The pass term is still negative with 3+ opponents** (−1.5 to −4.3 per episode). Interceptions stay at 0.6–1.6 per episode and balls out at 0.3–0.5.
5. Peak scoring is still in the early S2 checkpoint (3000), not at the end.

## Findings: round3, five-term reward (2026-12-02)

Round3 used the earlier capped situation reward, probability-weighted pass payouts and training lineups up to 5v5. One run on a GB10, 1024 environments, FastSAC defaults, 30,000 iterations, `--partners` round2. Evaluation as below: 20 episodes per held-out lineup (teammates, opponents), 30 s, full-speed chaser. p is the mean arrival chance per kick (`p_at_kick / kicks`).

| Checkpoint | Goals for: 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5 | Ball progress m (same lineups) | Kicks per episode, 0,1 / 0,5 | p per kick, 0,1 / 0,5 |
|---|---|---|---|---|
| round2 4000 (previous best) | 0.20 / 0.35 / 0 / 0 / 0 / 0 | 2.19 / 2.23 / −0.05 / −0.07 / −0.54 / −0.28 | – | – |
| round3 2000 (S2) | **0.80 / 0.85** / 0 / 0 / 0.05 / 0 | 3.69 / 3.65 / 0.77 / −0.03 / 1.30 / 1.07 | 5.05 / 3.75 | 0.68 / 0.05 |
| round3 15000 (S3) | 0 / 0 / 0 / 0 / 0 / 0 | 1.30 / 1.89 / 0.76 / −0.21 / 0.77 / 0.02 | 3.15 / 3.00 | 0.43 / 0.00 |
| round3 30000 (S3) | 0 / 0 / 0 / 0 / 0 / 0 | 1.44 / 1.72 / 0.04 / 0.06 / 1.17 / 0.75 | 2.95 / 1.80 | 0.50 / 0.03 |

1. **The new reward learns the one-opponent case.** Gates passed at iterations 500, 1,300 and 2,400 (round1 hit the S1 cap; round2 needed about 4,500 iterations for S1). Checkpoint 2000 scores 0.85 per episode against the full-speed chaser, more than twice the previous best.
2. **Forgetting is unchanged.** S3 (teammates) never scores in training (0–3 % of episodes) and by 15,000 empty-field and one-opponent scoring is gone. Ball progress stays positive with teammates, unlike round2.
3. **Crowded kicks are cheap to judge but rarely good.** With 5 opponents p is about 0.05, so a kick pays about c_loss. The policy kicks less over training (0,5: 3.75 → 1.8 per episode) instead of finding safe lanes. Interceptions stay at 1–2 per episode.
4. **Situation is negative in every lineup** (−0.7 to −2.7 per episode). It telescopes, so this is S(end) − S(start): episodes start with the learner near the ball and end with it farther away.
5. **No exploit seen** in the numbers: passes out of bounds stay at 0–0.05 per episode, and the target cap leaves weak kicks at goal unrewarded.

Next: rehearse S0/S1 scenarios in S3 at a small weight, then look at the replays before tuning `w_situation`, `w_pass` and `c_loss`.

## Findings (2026-12-02, previous reward)

These runs used the previous reward (progress, pass on realized end, lose_ball; no situation term).

Three runs on one GB10, 1024 environments, FastSAC defaults, about 8 iterations/s. Evaluation: 20 episodes per held-out lineup, 30 s, full-speed chaser. Lineups are (teammates, opponents).

| Run | Checkpoint | Goals for: 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5 | Goals against, mean of the five lineups with opponents |
|---|---|---|---|
| round1 (18 s episodes, chaser 0.35 m/s) | 20000 | 0 / 0 / 0 / 0 / 0 / 0 | 0.16 |
| round1b (30 s, chaser 0.15–0.35 m/s in training) | 2000 (end of S0) | **1.00** / 0 / 0 / 0 / 0 / 0 | 0.10 |
| round1b | 12000 (end of S1) | 0.20 / 0.10 / 0 / 0.10 / 0 / 0 | 0.15 |
| round1b | 30000 | 0 / 0 / 0 / 0 / 0 / 0 | 0.11 |
| round2 (`--partners` round1b) | 4000 (end of S1) | 0.20 / **0.35** / 0 / 0 / 0 / 0 | 0.13 |
| round2 | 30000 | 0.20 / 0 / 0 / 0 / 0 / 0 | 0.08 |

What we learned:

1. **The empty field is easy.** S0 passes its gate in 1,000–1,600 iterations, and the S0 checkpoint scores in every held-out empty-field episode.
2. **18 s episodes were too short.** Robots walk at most 0.35 m/s forward and 0.25 m/s sideways. Dribbling from the own half takes most of 18 s, so round1 was rerun as round1b with 30 s episodes.
3. **One full-speed chaser is hard.** The scripted chaser walks onto the ball and pins it, often against the sideline. It is as fast as the learner. In round1 and round1b the learner never reached the 0.4 goal gate. S1 and S2 ended at their iteration caps.
4. **Round-1 partners make S1 learnable.** In round2 most S1 opponents are weak round-1 checkpoints. It passed the S1 gate at about iteration 4,500, and its S1 checkpoint is the only one that scores against the full-speed chaser (0.35 goals per episode).
5. **The curriculum forgets.** Each stage drops the earlier scenarios, so skill decays: empty-field goals fall from 1.00 to 0.20 to 0. **Next change:** keep earlier scenarios in later stages with a small weight (rehearsal).
6. **Against 3–5 opponents nobody scores.** The learner rarely has the ball (possession_ego 0.02–0.10) and loses about 1–2 kicks per episode to interceptions. Round2's final checkpoint still moves the ball forward (+0.5 to +1.2 m per episode, where round1b went backwards) and kicks out less, so the team stages teach something, but not scoring. Unsolved crowded lineups may also need more iterations.
7. **Not tested in a run:**
   - `c_loss = −2` and the pass expectation were not tuned.
   - γ = 0.97 looks only about 2.7 s ahead, which may be too short for build-up play.
   - Circling, ping-pong and out-of-bounds kicks were not observed as dominant behaviours. Ball-out rate was 0–0.8 per episode, highest with 5 opponents.

Suggested next steps, in order:
- rehearsal of earlier stages
- keep weak partner checkpoints in S1 (round-2 style) and slower chasers in the pool
- a longer budget for the crowded stages
- then tune `c_loss` and γ
