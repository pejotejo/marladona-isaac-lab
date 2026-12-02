from soccer_eval import signals
from soccer_eval.rewards import Reward


def terms(w, memory):
    return {
        "control": signals.ego_has_ball(w),
        "win_ball": signals.possession_gained(w),
        "lose_ball": signals.possession_lost(w),
        "progress": signals.ball_progress(w),
        "goal": signals.goals_for(w),
        "ball_out": signals.ball_out(w),
    }


WEIGHTS = {"control": 0.01, "win_ball": 1.0, "lose_ball": -1.0, "progress": 1.0, "goal": 10.0, "ball_out": -5.0}
REWARD = Reward(terms, WEIGHTS)
