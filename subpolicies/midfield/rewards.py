from dataclasses import dataclass

import torch
from soccer_eval import signals
from soccer_eval.rewards import Reward


@dataclass(frozen=True)
class MidfieldConfig:
    # Weights of the five reward terms.
    w_goal: float = 10.0
    w_conceded: float = 10.0
    w_progress: float = 1.0
    w_situation: float = 1.0
    w_pass: float = 1.0
    # Pass value, in metres.
    c_loss: float = -2.0  # Value of a lost ball, in metres of progress.
    # Arrival chance p: how far an opponent can reach while the ball travels.
    sigma0: float = 0.12
    width_k: float = 1.0
    opp_max_speed: float = 0.35
    min_ball_speed: float = 0.10
    # When a pass in flight counts as arrived.
    rest_speed: float = 0.04
    arrive_radius: float = 0.16


CONFIG = MidfieldConfig()


def terms(w, memory, cfg=CONFIG):
    """The midfielder's reward. One named term per line; weights below."""
    payout, diagnostics = pass_reward(w, memory, cfg)
    return {
        "goal": goal(w),
        "conceded": conceded(w),
        "progress": progress(w),
        "situation": situation(w),
        "pass": payout,
        **diagnostics,
    }


WEIGHTS = {
    "goal": CONFIG.w_goal,
    "conceded": CONFIG.w_conceded,
    "progress": CONFIG.w_progress,
    "situation": CONFIG.w_situation,
    "pass": CONFIG.w_pass,
}
REWARD = Reward(terms, WEIGHTS)


def goal(w):
    """1 when we score."""
    return (w.goal > 0).float()


def conceded(w):
    """-1 when the opponent scores."""
    return torch.where(w.goal < 0, -1.0, 0.0)


def progress(w):
    """P(ball now) - P(ball before), P = minus the ball's distance to the opponent goal centre.
    Telescopes: forward and back nets 0. With no previous snapshot, the term is zero."""
    before = w.prev.ball_pos if w.prev is not None else w.ball_pos
    return signals.goal_progress(w.ball_pos, w.field_length) - signals.goal_progress(before, w.field_length)


def situation(w):
    """What our side changed in S = (ball to nearest active opponent) - (ball to nearest active own player):
    S(ball_used, opponents before, ours now) - S(ball before, opponents before, ours before).
    Opponents stay where they were, so their movement earns nothing. "Ours" is every active own player,
    teammates included. ball_used is the ball now, or the ball before when an opponent owned it on either
    step. A contested touch does not establish ownership. While the ball is loose or ours on both
    steps, dribbling at constant distance contributes zero to the own-player part. Each side's
    distance change is zero if either distance has no active player to measure.
    With no previous snapshot, the term is zero."""
    prev = w.prev if w.prev is not None else w
    opponent_ball = (w.owner_team == 1) | (prev.owner_team == 1)
    ball = torch.where(opponent_ball[:, None], prev.ball_pos, w.ball_pos)

    def nearest(ball, pose, active):  # inf when nobody on that side is active.
        distance = (pose[..., :2] - ball[:, None]).norm(dim=-1).masked_fill(~active, torch.inf)
        return distance.amin(dim=1) if pose.shape[1] else torch.full_like(ball[:, 0], torch.inf)

    opponent = (nearest(ball, prev.opp_pose, prev.opp_active)
                - nearest(prev.ball_pos, prev.opp_pose, prev.opp_active))
    own = nearest(ball, w.own_pose, w.own_active) - nearest(prev.ball_pos, prev.own_pose, prev.own_active)
    return torch.where(opponent.isfinite(), opponent, 0) - torch.where(own.isfinite(), own, 0)


def pass_reward(w, memory, cfg):
    """The value of a learner kick, paid once when it resolves, by its outcome:
    arrived (near target, teammate owns, rest, goal): gain = min(P(target), P(end)) - P(start);
    intercepted or out: c_loss;
    replaced by a new learner kick or timeout (outcome unknown): p * gain + (1 - p) * c_loss.
    p is the arrival chance estimated from lane geometry at the kick.
    Returns (payout, diagnostics)."""
    no = torch.zeros_like(w.t, dtype=torch.bool)
    if "pending" not in memory:  # The pass in flight: p, P(start), aim = P(target), target.
        zeros = torch.zeros_like(w.t)
        memory.update(pending=no.clone(), p=zeros, start=zeros.clone(), aim=zeros.clone(),
                      target=torch.zeros_like(w.ball_pos))

    def P(xy):
        return signals.goal_progress(xy, w.field_length)

    def value(p, start, aim, end, lost, arrived):
        gain = torch.minimum(aim, end) - start  # Up to the target but no further than the ball got.
        expected = p * gain + (1 - p) * cfg.c_loss  # Outcome unknown.
        return torch.where(lost, cfg.c_loss, torch.where(arrived, gain, expected))

    prev = w.prev if w.prev is not None else w
    kicked = w.kicked if w.kicked is not None else no
    timeout = w.timeout if w.timeout is not None else no
    origin = w.kick_origin if w.kick_origin is not None else prev.ball_pos
    speed = signals.estimated_ball_speed(w)
    out = signals.ball_out(w)
    goal_scored = w.goal != 0  # Either side.

    # Settle the pending pass. A replacement kick ends it at the new origin and hides its outcome.
    pending = memory["pending"]
    intercepted = ~out & ~goal_scored & (w.owner_team == 1)
    near = (w.ball_pos - memory["target"]).norm(dim=-1) <= cfg.arrive_radius
    teammate = (w.owner_team == 0) & (w.owner_robot != 0)
    rest = speed < cfg.rest_speed
    arrived = ~out & ~intercepted & (near | teammate | rest | goal_scored)
    ended = pending & (out | intercepted | arrived | kicked | timeout)
    seen = ended & ~kicked
    end = P(torch.where(kicked[:, None], origin, w.ball_pos))
    lost, reached = seen & (out | intercepted), seen & arrived
    earned = value(memory["p"], memory["start"], memory["aim"], end, lost, reached)
    payout = torch.where(ended, earned, 0)

    p = torch.zeros_like(w.t)
    settled = started = no
    if w.kicked is not None and w.kick_target is not None:
        # Settle a match-ending kick immediately and store any other kick for a later step.
        opponents = w.kick_opponents if w.kick_opponents is not None else prev.opp_pose[..., :2]
        p = signals.arrival_chance(origin, w.kick_target, opponents, w.opp_active, speed, cfg)
        start, aim = P(origin), P(w.kick_target)
        settled = kicked & (out | goal_scored | timeout)
        immediate_value = value(p, start, aim, P(w.ball_pos), out, goal_scored)
        payout = payout + torch.where(settled, immediate_value, 0)

        started = kicked & ~settled
        memory["p"] = torch.where(started, p, memory["p"])
        memory["start"] = torch.where(started, start, memory["start"])
        memory["aim"] = torch.where(started, aim, memory["aim"])
        memory["target"] = torch.where(started[:, None], w.kick_target, memory["target"])
    elif w.kicked is not None and kicked.any():
        raise ValueError("A learner kick requires a target")
    memory["pending"] = started | (pending & ~ended)

    return payout, {
        "kicks": kicked,
        "passes_arrived": (seen & arrived) | (settled & goal_scored),
        "passes_intercepted": seen & intercepted,
        "passes_out": (seen & out) | (settled & out),
        "p_at_kick": torch.where(kicked, p, 0),
    }
