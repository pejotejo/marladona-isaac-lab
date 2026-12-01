from soccer_eval.behaviors import passive_defender, still
from soccer_eval.scenario import Curriculum, Robot, Scenario, Scripted, Stage
from soccer_eval.spawn import Box, NearBall


def midfield(name, ball, extra_defender=False):
    own = [Robot(NearBall(0.13, 0.22))]
    opp = [Robot(Box((0.55, 0.78), (-0.25, 0.25)), control=Scripted(passive_defender))]
    if extra_defender:
        opp.append(Robot(Box((0.35, 0.50), (0.35, 0.65)), control=Scripted(still)))
    return Scenario(name, ball, own, opp, duration_s=12.0)


OPEN = midfield("central", Box((-0.48, -0.22), (-0.24, 0.24)))
PRESSURED = midfield("pressured", Box((-0.15, 0.12), (-0.35, 0.35)), True)
TRAIN = Curriculum(
    [Stage({OPEN: 0.7, PRESSURED: 0.3}, until_iteration=2500), Stage({OPEN: 0.3, PRESSURED: 0.7})]
)
EVAL = [
    midfield("eval_left", Box((-0.20, 0.10), (0.56, 0.76))),
    midfield("eval_right", Box((-0.20, 0.10), (-0.76, -0.56)), True),
]
