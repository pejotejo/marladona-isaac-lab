import torch


def has_ball(w):
    return w.owner_team == 0


def ego_has_ball(w):
    return has_ball(w) & (w.owner_robot == 0)


def passing_lane(w):
    carrier = w.own_pose[:, 1, :2]
    segment = w.own_pose[:, 0, :2] - carrier
    offset = w.opp_pose[..., :2] - carrier[:, None]
    along = (offset * segment[:, None]).sum(-1) / segment.square().sum(-1, keepdim=True).clamp_min(1e-6)
    nearest = offset - along.clamp(0, 1)[..., None] * segment[:, None]
    clearance = nearest.norm(dim=-1).masked_fill(~w.opp_active, torch.inf).amin(dim=1)
    return clearance.clamp(max=0.6) / 0.6


def possession_lost(w):
    return (
        (w.prev.last_owner_team == 0) & (w.last_owner_team == 1)
        if w.prev
        else torch.zeros_like(has_ball(w))
    )


def possession_gained(w):
    return (
        (w.prev.last_owner_team == 1) & (w.last_owner_team == 0)
        if w.prev
        else torch.zeros_like(has_ball(w))
    )


def ball_progress(w):
    return w.ball_pos[:, 0] - w.prev.ball_pos[:, 0] if w.prev else torch.zeros_like(w.t)


def goals_for(w):
    return w.goal > 0


def goals_against(w):
    return w.goal < 0


def ball_out(w):
    beyond_goal = (w.ball_pos[:, 0].abs() > w.field_length / 2) & (
        w.ball_pos[:, 1].abs() < w.goal_width / 2
    )
    return ~w.ball_in_field & ~beyond_goal & (w.goal == 0)


def ego_ball_distance(w):
    return (w.ball_pos - w.own_pose[:, 0, :2]).norm(dim=-1)


def touch_time(w):
    time = torch.where(ego_has_ball(w), w.t, torch.inf)
    if w.prev:
        time = torch.minimum(time, torch.where(ego_has_ball(w.prev), w.prev.t, torch.inf))
    return time


def elapsed(w):
    return torch.full_like(w.t, w.dt)


EVENTS = {
    "goal": lambda w: w.goal != 0,
    "ball_out": ball_out,
    "possession_gained": possession_gained,
    "possession_lost": possession_lost,
}
