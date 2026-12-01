from soccer_eval.behaviors import chase, passive_defender
from soccer_eval.scenario import Curriculum, Robot, Scenario, Scripted, Stage
from soccer_eval.spawn import Box, NearBall


def duel(name, ball, angle, opponent):
    learner = Robot(NearBall(0.14, 0.23, angle=(2.3, 3.9)))
    rival = Robot(NearBall(0.30, 0.85, angle=angle, min_gap=0.28), control=opponent)
    return Scenario(name, ball, [learner], [rival], duration_s=10.0)


challenge = Scripted(chase, speed=(0.22, 0.35))
approach = Scripted(chase, speed=(0.06, 0.14))
screen = Scripted(passive_defender, depth=(-0.5, -0.15), speed=(0.16, 0.28))
centre = Box((-0.32, 0.12), (-0.25, 0.25))
TRAIN = Curriculum(
    [
        Stage(
            {
                duel("head_on", centre, (-0.6, 0.6), challenge): 0.5,
                duel("side_approach", centre, (0.8, 2.1), approach): 0.25,
                duel("screen", centre, (-1.6, -0.4), screen): 0.25,
            }
        )
    ]
)
EVAL = [
    duel("eval_wide_challenge", Box((-0.20, 0.15), (0.40, 0.65)), (-1.5, -0.5), challenge),
    duel("eval_deep_screen", Box((-0.58, -0.40), (-0.42, -0.22)), (-0.4, 0.5), screen),
]
