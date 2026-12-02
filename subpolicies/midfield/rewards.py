from dataclasses import dataclass

import torch
from soccer_eval import signals
from soccer_eval.rewards import Reward


@dataclass(frozen=True)
class MidfieldConfig:
    w_goal: float = 10.0
    w_conceded: float = 10.0
    w_progress: float = 1.0
    w_situation: float = 1.0
    w_pass: float = 1.0
    c_loss: float = -2.0  # Value of a lost ball, in metres of progress.
    situation_cap: float = 3.0  # Ball distances count up to this many metres.
    sigma0: float = 0.12
    width_k: float = 1.0
    opp_max_speed: float = 0.35
    min_ball_speed: float = 0.10
    rest_speed: float = 0.04
    arrive_radius: float = 0.16


CONFIG = MidfieldConfig()


def progress(ball, prev_ball, field_length):
    """Change of P, minus the ball's distance to the opponent goal centre. Telescopes."""
    return signals.goal_progress(ball, field_length) - signals.goal_progress(prev_ball, field_length)


def nearest(ball, pos, active, cap):
    if pos.shape[1] == 0:
        return torch.full_like(ball[:, 0], cap)
    distance = (pos - ball[:, None]).norm(dim=-1).masked_fill(~active, torch.inf)
    return distance.amin(dim=1).clamp(max=cap)


def situation(ball, own_pos, own_active, opp_pos, opp_active, cap):
    """S: how much closer our nearest player is to the ball than theirs."""
    return nearest(ball, opp_pos, opp_active, cap) - nearest(ball, own_pos, own_active, cap)


def pass_value(p, start, goal_side, end, c_loss):
    """p * gain + (1 - p) * c_loss. The gain counts up to the target but no further than the ball
    got, so aiming at goal cannot earn credit for distance the ball never travelled."""
    return p * (torch.minimum(goal_side, end) - start) + (1 - p) * c_loss


def pass_outcome(ball, target, owner_team, owner_robot, out, goal, ball_speed, cfg):
    """How a pass in flight ends this step, besides out: (intercepted, arrived)."""
    intercepted = ~out & ~goal & (owner_team == 1)
    near = (ball - target).norm(dim=-1) <= cfg.arrive_radius
    teammate = (owner_team == 0) & (owner_robot != 0)
    rest = ball_speed < cfg.rest_speed
    arrived = ~out & ~intercepted & (near | teammate | rest | goal)
    return intercepted, arrived


def terms(w, memory, cfg=CONFIG):
    prev = w.prev or w
    no = torch.zeros_like(w.t, dtype=torch.bool)
    kicked = w.kicked if w.kicked is not None else no
    timeout = w.timeout if w.timeout is not None else no
    if "pending" not in memory:
        zeros = torch.zeros_like(w.t)
        memory.update(pending=no.clone(), p=zeros, start=zeros.clone(), aim=zeros.clone(),
                      target=torch.zeros_like(w.ball_pos))
    pending, target = memory["pending"], memory["target"]
    speed = signals.estimated_ball_speed(w)
    out = signals.ball_out(w)
    goal = w.goal != 0
    origin = w.kick_origin if w.kick_origin is not None else prev.ball_pos
    # Where a pass ends: the ball now, or where a new kick launched it.
    end = signals.goal_progress(torch.where(kicked[:, None], origin, w.ball_pos), w.field_length)

    # The pending pass ends on its outcome, a new kick or timeout. Out pays a certain loss.
    intercepted, arrived = pass_outcome(w.ball_pos, target, w.owner_team, w.owner_robot, out, goal, speed, cfg)
    ended = pending & (out | intercepted | arrived | kicked | timeout)
    seen = ended & ~kicked  # A new kick hides how the old pass ended.
    value = pass_value(memory["p"], memory["start"], memory["aim"], end, cfg.c_loss)
    payout = torch.where(ended, torch.where(seen & out, cfg.c_loss, value), 0)

    # A new kick pays when it resolves later; only an episode-ending step settles it at once.
    p = torch.zeros_like(w.t)
    if w.kicked is not None and w.kick_target is not None:
        opponents = w.kick_opponents if w.kick_opponents is not None else prev.opp_pose[..., :2]
        p = signals.arrival_chance(origin, w.kick_target, opponents, w.opp_active, speed, cfg)
        start = signals.goal_progress(origin, w.field_length)
        aim = signals.goal_progress(w.kick_target, w.field_length)
        now = signals.goal_progress(w.ball_pos, w.field_length)
        settled = kicked & (out | goal | timeout)
        payout = payout + torch.where(settled, torch.where(out, cfg.c_loss, pass_value(p, start, aim, now, cfg.c_loss)), 0)
        started = kicked & ~settled
        memory["p"] = torch.where(started, p, memory["p"])
        memory["start"] = torch.where(started, start, memory["start"])
        memory["aim"] = torch.where(started, aim, memory["aim"])
        memory["target"] = torch.where(started[:, None], w.kick_target, target)
    else:
        if w.kicked is not None and kicked.any():
            raise ValueError("A learner kick requires a target")
        settled = started = no
    memory["pending"] = started | (pending & ~ended)

    own, opp = w.own_pose[..., :2], w.opp_pose[..., :2]
    before = situation(prev.ball_pos, prev.own_pose[..., :2], prev.own_active, prev.opp_pose[..., :2],
                       prev.opp_active, cfg.situation_cap)
    return {
        "goal": (w.goal > 0).float(),
        "conceded": torch.where(w.goal < 0, -1.0, 0.0),
        "progress": progress(w.ball_pos, prev.ball_pos, w.field_length),
        "situation": situation(w.ball_pos, own, w.own_active, opp, w.opp_active, cfg.situation_cap) - before,
        "pass": payout,
        "kicks": kicked,
        "passes_arrived": (seen & arrived) | (settled & goal),
        "passes_intercepted": seen & intercepted,
        "passes_out": (seen & out) | (settled & out),
        "p_at_kick": torch.where(kicked, p, 0),
    }


WEIGHTS = {
    "goal": CONFIG.w_goal,
    "conceded": CONFIG.w_conceded,
    "progress": CONFIG.w_progress,
    "situation": CONFIG.w_situation,
    "pass": CONFIG.w_pass,
}
REWARD = Reward(terms, WEIGHTS)
