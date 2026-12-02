# Midfield

The learner attacks +x. Positions and distances are field-centred metres. Every run uses field level (3, 3) and five physical slots per team. Missing robots park off-field and have false active masks. Actors see the same observation shape throughout both rounds.

## What earns reward

Let P(b) be minus the Euclidean distance from the ball to the centre of the opponent goal. With equal progress and pass weights, a safe carry or unopposed pass earns exactly the change in P. Circling back to the same point earns zero.

| Term | Payment |
|---|---|
| goal | +10 for an own-team score |
| conceded | −10 for an opponent score |
| progress | Change in P while the ball is outside a learner pass |
| pass | Once on resolution. For arrival or interception, (P(end) − P(kick)) + (1 − p) × c_loss. For out of play, c_loss. |
| lose_ball | c_loss once for an own-to-opponent possession change or a non-goal exit. A pass resolving on this step already accounts for the event. |

All constants live in `MidfieldConfig` in `rewards.py`. The two movement weights start at 1 and c_loss defaults to −2. A pass pays the realized change in P, so P telescopes across carries and passes alike. The lane model only prices the risk: every resolved pass costs (1 − p) × c_loss, the expected loss, whether it arrived or was intercepted. Any closed loop of carries and passes therefore nets the sum of its risk charges, which is never positive, for every c_loss ≤ 0.

### Kick and flight

The simulator latches an action request and walks the robot into kicking position. The adapter listens to the physics substep that actually applies the impulse. It records only the blue learner (slot 0), using the manager's latched target scaled by the field half-dimensions and rotated into the ego frame. Ball and defender positions come from the geometry at execution. The lane model uses the distance travelled between the control step's two ball positions divided by dt. A late kick can yield a smaller estimate because this interval includes time before contact.

For each active defender, project its position onto the finite segment from launch to target. Let d be its perpendicular distance to that closest point, and s its distance along the segment from launch. Define

```text
t       = s / max(estimated ball speed, min_ball_speed)
sigma   = sigma0 + width_k × opp_max_speed × t
stop    = exp(−d² / (2 × sigma²))
p       = product of (1 − stop) over active defenders
```

The product assumes independent interception chances. Empty lanes have p = 1. Defaults are sigma0 = 0.12 m, width_k = 1, opp_max_speed = 0.35 m/s (simulator forward command limit), min_ball_speed = 0.10 m/s, rest_speed = 0.04 m/s, and arrive_radius = 0.16 m. Only defender positions enter the model. Rest uses the raw, unclamped position-derived speed.

Each environment holds one pending pass with its launch P, target and p. Pre-kick motion still earns dense progress. All subsequent motion through resolution belongs to the pass. On a replacement kick, the old pass arrives at the new launch point first. A goal resolves as arrived and independently pays the scoring term. A non-goal exit pays certain loss. Otherwise opponent possession resolves as intercepted. Own possession gained (including a change of own robot), proximity to target or coming to rest in play resolves as arrived. Mere continued possession by the kicker does not count as a reception. Rest becomes eligible on the following control step, allowing a last-substep impulse to move the ball. A timeout settles any remaining flight at its final position. Terminal events can settle the new pass on the kick step. Episode resets clear only that environment's state.

Evaluation counts kicks, arrived/intercepted/out resolutions and ball exits. `mean_p_at_kick` averages over kicks in each episode. Episodes with zero kicks have a missing mean. The report averages the available episode means.

## Curriculum

Each match lasts up to 30 s and ends on a goal or ball exit. Training samples the ball across the own half and midfield, the learner nearby with random yaw, and additional robots over broad, separated spawn regions. Every 100 iterations the gate uses mean goals scored per completed episode over the whole interval. Each gated stage lasts at least 500 iterations. The iteration caps keep a stage the policy cannot pass from using the whole 30,000-iteration budget. The next reset uses the new stage.

| Stage | Teammates | Opponents | Advance at goals per episode | Or at iteration |
|---|---|---|---|---|
| S0 | 0 | 0 | ≥ 0.7 | 5,000 |
| S1 | 0 | 1 | ≥ 0.4 | 12,000 |
| S2 | 0 | 1–5, counts equally likely | ≥ 0.3 | 18,000 |
| S3 | 1–4 | 1–5, all 20 roster pairs equally likely | Final | — |

Opponents independently sample chase (training speed uniform in 0.15–0.35 m/s; robots walk at most 0.35 m/s, so a full-speed chaser is as fast as the learner), wander, simulator player bot or self-play with equal probability per episode. Teammates sample self-play (85%) or wander (15%). Wander follows seeded waypoints and chases a nearby ball. Self-play samples the five latest checkpoints of this run, of each partner run directory, and every partner file given directly. It refreshes current-run and partner directories on reset draws at most every 250 steps. It falls back to chase until a checkpoint exists. FastSAC saves every 1,000 iterations and at the end of training.

Held-out matches use a wide starting region and a learner facing the ball. The six (teammates, opponents) rosters are (0,0), (0,1), (0,3), (0,5), (2,3) and (4,5). Opponent slots cycle through chase, fixed-seed wander and the player bot. Self-play teammates run the evaluated checkpoint deterministically.

## Run

```sh
# Round 1
uv run python -m subpolicies train midfield --device cuda:0 --tag round1

# Round 2. Set ROUND1 to the run directory printed above.
uv run python -m subpolicies train midfield --device cuda:1 --tag round2 --partners "$ROUND1"

uv run python -m subpolicies eval midfield --run "$ROUND1" --device cuda:0 --episodes 20
uv run python -m subpolicies.midfield.reward_checks
```

Round 2 starts a fresh learner and curriculum. Round 1 checkpoints become available to partners at the first self-play draw in S1. Both training commands accept `--num_envs` and `--iterations`. Choose a device present on the host. A partner file must use the same actor observation and action shapes.

On ARM hosts (DGX Spark / GB10) Isaac Sim needs `export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1`, and `psutil` builds from source (install `gcc python3-dev`).

## Findings (2026-12-02)

Three runs on one GB10, 1024 environments, FastSAC defaults, about 8 iterations/s. Evaluation: 20 episodes per held-out lineup, 30 s, full-speed chaser. Lineups are (teammates, opponents).

| Run | Checkpoint | Goals for: 0,0 / 0,1 / 0,3 / 0,5 / 2,3 / 4,5 | Goals against, mean of the five lineups with opponents |
|---|---|---|---|
| round1 (18 s episodes, chaser 0.35 m/s) | 20000 | 0 / 0 / 0 / 0 / 0 / 0 | 0.16 |
| round1b (30 s, chaser 0.15–0.35 m/s in training) | 2000 (end of S0) | **1.00** / 0 / 0 / 0 / 0 / 0 | 0.12 |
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
