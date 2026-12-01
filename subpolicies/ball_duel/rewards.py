from soccer_eval import signals
from soccer_eval.rewards import Reward

REWARDS = [
    Reward("control", signals.ego_has_ball, 0.01),
    Reward("win_ball", signals.possession_gained, 1.0),
    Reward("lose_ball", signals.possession_lost, -1.0),
    Reward("progress", signals.ball_progress, 1.0),
    Reward("goal", signals.goals_for, 10.0),
    Reward("ball_out", signals.ball_out, -5.0),
]
