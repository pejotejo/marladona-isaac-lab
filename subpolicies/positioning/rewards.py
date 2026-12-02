import torch
from soccer_eval import signals
from soccer_eval.rewards import Reward


def carrier_last_owned(w):
    return (w.last_owner_team == 0) & (w.last_owner_robot == 1)


def spacing(w):
    ego = w.own_pose[:, 0, :2]
    carrier_distance = (ego - w.own_pose[:, 1, :2]).norm(dim=1)
    opponent_distance = (ego[:, None] - w.opp_pose[..., :2]).norm(dim=-1)
    free_space = opponent_distance.masked_fill(~w.opp_active, torch.inf).amin(dim=1).clamp(max=0.6) / 0.6
    return carrier_last_owned(w) * (1 - (carrier_distance - 1.2).abs() / 1.2).clamp_min(0) * free_space


def received(w):
    if w.prev is None:
        return torch.zeros_like(w.t, dtype=torch.bool)
    return signals.ego_has_ball(w) & (w.prev.owner_team < 0) & carrier_last_owned(w.prev)


def terms(w, memory):
    return {
        "passing_lane": signals.passing_lane(w) * carrier_last_owned(w),
        "spacing": spacing(w),
        "receive": received(w),
        "lose_ball": signals.possession_lost(w),
    }


WEIGHTS = {"passing_lane": 0.015, "spacing": 0.015, "receive": 5.0, "lose_ball": -1.0}
REWARD = Reward(terms, WEIGHTS)
