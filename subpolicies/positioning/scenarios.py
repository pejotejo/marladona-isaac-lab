from soccer_eval.behaviors import carrier, chase, passive_defender
from soccer_eval.scenario import Curriculum, Robot, Scenario, Scripted, Stage
from soccer_eval.spawn import Box, NearBall


def support(name, ball, receiver, heading, defender, opponent_x=(0.15, 0.55)):
    passer = Robot(
        NearBall(0.14, 0.18, angle=(2.95, 3.35), min_gap=0.14),
        control=Scripted(carrier, speed=(0.16, 0.30), heading=heading, pass_after=(2.0, 5.0), min_lane=0.5),
    )
    opponent = Robot(Box(opponent_x, (-0.35, 0.35), min_gap=0.45), control=defender)
    return Scenario(name, ball, [Robot(receiver), passer], [opponent], duration_s=10.0)


screen = Scripted(passive_defender, depth=(-0.55, -0.32), speed=(0.12, 0.22))
press = Scripted(chase, speed=(0.18, 0.30))
TRAIN = Curriculum(
    [
        Stage(
            {
                support(
                    "left_support",
                    Box((-0.58, -0.32), (0.15, 0.43)),
                    Box((-0.06, 0.32), (-0.45, 0.08)),
                    (-0.6, -0.2),
                    screen,
                ): 0.5,
                support(
                    "right_support",
                    Box((-0.42, -0.24), (-0.52, -0.25)),
                    Box((0.05, 0.4), (0.10, 0.42)),
                    (0.1, 0.55),
                    press,
                ): 0.5,
            }
        )
    ]
)
EVAL = [
    support(
        "eval_short_pass",
        Box((-0.28, -0.18), (-0.10, 0.04)),
        Box((0.13, 0.21), (-0.12, 0.02)),
        (-0.15, 0.15),
        screen,
        opponent_x=(0.58, 0.74),
    ),
    support(
        "eval_crossfield",
        Box((-0.12, 0.02), (0.54, 0.70)),
        Box((0.22, 0.44), (-0.53, -0.34)),
        (-0.75, -0.35),
        press,
        opponent_x=(0.58, 0.74),
    ),
]
