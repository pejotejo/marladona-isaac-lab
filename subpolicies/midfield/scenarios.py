from math import pi

from soccer_eval.behaviors import chase, wander
from soccer_eval.scenario import (
    Bot,
    Curriculum,
    OneOf,
    Robot,
    Scenario,
    Scripted,
    SelfPlay,
    Stage,
)
from soccer_eval.spawn import Box, NearBall

# Robots walk at most 0.35 m/s. A full-speed chaser is as fast as the learner, so training
# also meets slower ones; evaluation always uses the full-speed chaser.
GREEDY = Scripted(chase, speed=0.35)
TRAIN_GREEDY = Scripted(chase, speed=(0.15, 0.35))
WANDER = Scripted(wander, seed=(0, 100000), speed=(0.16, 0.32))
SELF = SelfPlay(pool=5, fallback=TRAIN_GREEDY)
OPPONENT = OneOf(TRAIN_GREEDY, WANDER, Bot("player"), SELF)
TEAMMATE = OneOf(SELF, WANDER, weights=(0.85, 0.15))

TRAIN_BALL = Box((-0.86, 0.16), (-0.78, 0.78))
TRAIN_ROBOT = Box((-0.82, 0.88), (-0.80, 0.80), min_gap=0.25)
EVAL_BALL = Box((-0.80, -0.18), (0.65, 0.86))
EVAL_ROBOT = Box((-0.72, 0.82), (-0.86, 0.70), min_gap=0.25)


def match(name, mates, opponents, held_out=False):
    spot = EVAL_ROBOT if held_out else TRAIN_ROBOT
    own = [Robot(NearBall(0.18, 0.55), yaw="face_ball" if held_out else (-pi, pi))]
    own += [Robot(spot, control=SELF if held_out else TEAMMATE) for _ in range(mates)]
    fixed = (GREEDY, Scripted(wander, seed=37), Bot("player"))
    opp = [Robot(spot, control=fixed[i % len(fixed)] if held_out else OPPONENT) for i in range(opponents)]
    return Scenario(name, EVAL_BALL if held_out else TRAIN_BALL, own, opp, duration_s=30.0)  # 18 s was too short to cross the field at 0.35 m/s


# Advance once the policy scores often enough; the iteration caps keep a hard stage from eating the budget.
# Training stays at most 3v3; evaluation goes up to 5v5 (team_size 5 keeps one observation shape).
TRAIN = Curriculum([
    Stage({match("empty", 0, 0): 1}, until=lambda m: m["goals_for"] >= 0.7, min_iterations=500,
          until_iteration=5000),
    Stage({match("single", 0, 1): 1}, until=lambda m: m["goals_for"] >= 0.4, min_iterations=500,
          until_iteration=12000),
    Stage({match(f"pressure_{n}", 0, n): 1 for n in range(1, 4)},
          until=lambda m: m["goals_for"] >= 0.3, min_iterations=500, until_iteration=18000),
    Stage({match(f"team_{m}_{n}", m, n): 1 for m in range(1, 3) for n in range(1, 4)}),
])
EVAL = [match(f"eval_{m}_{n}", m, n, True) for m, n in ((0, 0), (0, 1), (0, 3), (0, 5), (2, 3), (4, 5))]
