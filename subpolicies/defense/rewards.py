from soccer_eval import signals
from soccer_eval.rewards import Reward


def win_ball(w):
    has_ball = signals.ego_has_ball(w)
    return has_ball & (w.prev.last_owner_team != 0) if w.prev else has_ball.new_zeros(has_ball.shape)


REWARDS = [
    Reward("win_ball", win_ball, 2.0),
    Reward("control", signals.ego_has_ball, 0.02),
    Reward("clearance", signals.ball_progress, 2.0),
    Reward("concede", signals.goals_against, -10.0),
    Reward("ball_out", signals.ball_out, -0.5),
]
