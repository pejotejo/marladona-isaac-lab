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
    # A ball slower than this has stopped, which ends the tracked kick.
    rest_speed: float = 0.04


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
    """The learner's distance to the ball now, measured from its previous position minus measured
    from its current position. Approaching the ball earns, staying at the same distance earns zero.
    Teammates earn the learner nothing. Zero when the learner is inactive or there is no previous snapshot."""
    prev = w.prev if w.prev is not None else w
    before = (prev.own_pose[:, 0, :2] - w.ball_pos).norm(dim=-1)
    now = (w.own_pose[:, 0, :2] - w.ball_pos).norm(dim=-1)
    return torch.where(prev.own_active[:, 0] & w.own_active[:, 0], before - now, 0)


def pass_reward(w, memory, cfg):
    """Settles each learner kick once, on top of the progress term, which pays the ball's movement
    as it happens. credited = P(ball now) - P(kick origin) is the progress already paid for it.
    The kick is tracked while the ball rolls, until the next touch, a stop, out, a goal or timeout:
    kept (a teammate owns it, the learner owns it again after it left, it rests, a goal, or a new learner kick): 0;
    lost (an opponent owns it, also on the kick step, or out): c_loss - credited, so both terms sum to c_loss;
    timeout: p * credited + (1 - p) * c_loss - credited.
    p is the lane-clearance chance over all active opponents, saved when the robot strikes the ball.
    Returns (payout, diagnostics)."""
    no = torch.zeros_like(w.t, dtype=torch.bool)
    if "pending" not in memory:  # The kick in flight: p, P(origin), and whether the ball has left the learner.
        zeros = torch.zeros_like(w.t)
        memory.update(pending=no.clone(), p=zeros, start=zeros.clone(), left=no.clone())

    def P(xy):
        return signals.goal_progress(xy, w.field_length)

    def settle(p, start):  # Lost or timed out; kept kicks pay nothing.
        credited = P(w.ball_pos) - start
        expected = p * credited + (1 - p) * cfg.c_loss
        return torch.where(lost, cfg.c_loss, expected) - credited

    prev = w.prev if w.prev is not None else w
    kicked = w.kicked if w.kicked is not None else no
    timeout = w.timeout if w.timeout is not None else no
    origin = w.kick_origin if w.kick_origin is not None else prev.ball_pos
    out = signals.ball_out(w)
    goal_scored = w.goal != 0  # Either side.
    intercepted = ~out & ~goal_scored & (w.owner_team == 1)
    lost = out | intercepted

    # Settle the tracked kick. A new learner kick closes it at the new origin: we kept the ball.
    pending = memory["pending"]
    learner = (w.owner_team == 0) & (w.owner_robot == 0)
    teammate = (w.owner_team == 0) & (w.owner_robot != 0)
    rest = signals.estimated_ball_speed(w) < cfg.rest_speed
    arrived = ~lost & (teammate | memory["left"] & learner | rest | goal_scored)
    closed = pending & (kicked | lost | arrived | timeout)
    seen = closed & ~kicked
    paid = seen & (lost | timeout & ~arrived)
    payout = torch.where(paid, settle(memory["p"], memory["start"]), 0)

    p = torch.zeros_like(w.t)
    settled_now = started = no
    if w.kicked is not None and w.kick_target is not None:
        # A kick lost or timed out on its own step settles now; a goal keeps it; anything else is tracked.
        opponents = w.kick_opponents if w.kick_opponents is not None else prev.opp_pose[..., :2]
        speed = signals.estimated_ball_speed(w)
        p = signals.arrival_chance(origin, w.kick_target, opponents, w.opp_active, speed, cfg)
        start = P(origin)
        settled_now = kicked & ~goal_scored & (lost | timeout)
        payout = payout + torch.where(settled_now, settle(p, start), 0)

        started = kicked & ~goal_scored & ~settled_now
        memory["p"] = torch.where(started, p, memory["p"])
        memory["start"] = torch.where(started, start, memory["start"])
    elif w.kicked is not None and kicked.any():
        raise ValueError("A learner kick requires a target")
    memory["pending"] = started | (pending & ~closed)
    memory["left"] = torch.where(started, ~learner, memory["left"] | ~learner)

    return payout, {
        "kicks": kicked,
        "passes_kept": (seen & arrived) | (kicked & goal_scored),
        "passes_intercepted": (seen & intercepted) | (kicked & intercepted),
        "passes_out": (seen & out) | (kicked & out),
        "intercepted_on_kick": kicked & intercepted,
        "p_at_kick": torch.where(kicked, p, 0),
    }
