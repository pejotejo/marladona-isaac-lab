from soccer_eval import signals
from soccer_eval.rewards import Reward


def win_ball(w):
    has_ball = signals.ego_has_ball(w)
    return has_ball & (w.prev.last_owner_team != 0) if w.prev else has_ball.new_zeros(has_ball.shape)


def terms(w, memory):
    return {
        "win_ball": win_ball(w),
        "control": signals.ego_has_ball(w),
        "clearance": signals.ball_progress(w),
        "concede": signals.goals_against(w),
        "ball_out": signals.ball_out(w),
    }


WEIGHTS = {"win_ball": 2.0, "control": 0.02, "clearance": 2.0, "concede": -10.0, "ball_out": -0.5}
REWARD = Reward(terms, WEIGHTS)
