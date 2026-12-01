from soccer_eval.behaviors import attacker, carrier
from soccer_eval.scenario import Curriculum, Robot, Scenario, Scripted, Stage
from soccer_eval.spawn import Box, NearBall


def attack(name, ball, rolling=False):
    defender = Robot(NearBall(0.65, 1.35, angle=(2.5, 3.8)))
    striker = Robot(
        NearBall(0.14, 0.19, angle=(-0.18, 0.18)),
        control=Scripted(attacker, speed=(0.22, 0.35), shoot_distance=(1.5, 2.5)),
    )
    return Scenario(
        name,
        ball,
        [defender],
        [striker],
        duration_s=12.0,
        ball_speed=(0.10, 0.22) if rolling else (0.0, 0.0),
        ball_heading=(2.9, 3.4),
    )


def passing_attack(name, ball, receiver):
    defender = Robot(Box((-0.65, -0.40), (-0.35, 0.35)))
    striker = Robot(receiver, control=Scripted(attacker, speed=0.30, shoot_distance=1.5, start_after=3.0))
    passer = Robot(
        NearBall(0.14, 0.18, angle=(-0.18, 0.18)),
        control=Scripted(carrier, speed=0.20, heading=(-0.3, 0.3), pass_after=(1.0, 3.0)),
    )
    return Scenario(name, ball, [defender], [striker, passer], duration_s=12.0)


TRAIN = Curriculum(
    [
        Stage(
            {
                attack("central_attack", Box((-0.25, 0.20), (-0.25, 0.25))): 0.4,
                attack("rolling_attack", Box((0.20, 0.45), (-0.45, 0.45)), True): 0.3,
                passing_attack("passing_attack", Box((0.3, 0.5), (0.1, 0.3)), Box((-0.15, 0.0), (0.0, 0.2))): 0.3,
            }
        )
    ]
)
EVAL = [
    attack("eval_close_shot", Box((-0.48, -0.33), (-0.12, 0.12))),
    attack("eval_wing_attack", Box((-0.12, 0.06), (0.48, 0.66)), True),
    passing_attack("eval_passing_attack", Box((0.12, 0.26), (-0.38, -0.22)), Box((-0.30, -0.18), (-0.3, -0.1))),
]
