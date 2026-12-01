from dataclasses import dataclass

import torch
from soccer_eval import signals
from soccer_eval.metrics import Metric
from soccer_eval.rewards import Reward


@dataclass(frozen=True)
class MidfieldConfig:
    w_goal: float = 10.0
    w_conceded: float = 10.0
    w_progress: float = 1.0
    w_pass: float = 1.0
    c_loss: float = -2.0
    sigma0: float = 0.12
    width_k: float = 1.0
    opp_max_speed: float = 0.35
    min_ball_speed: float = 0.10
    rest_speed: float = 0.04
    arrive_radius: float = 0.16


class Passes:
    """One pending kick per match. Rewards and metrics share the same transition."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.world = None

    def update(self, w):
        if self.world is w:
            return self
        cfg = self.cfg
        prev = w.prev
        if (self.world is None or prev is None or self.world.t.shape != w.t.shape
                or self.world.t.device != w.t.device):
            self.pending = torch.zeros_like(w.t, dtype=torch.bool)
            self.p = torch.zeros_like(w.t)
            self.start = torch.zeros_like(w.t)
            self.target = torch.zeros_like(w.ball_pos)
            self.kicks = torch.zeros_like(w.t)
            self.p_sum = torch.zeros_like(w.t)
        self.world = w
        reset = (w.t == 0) | (prev.t == 0 if prev is not None else True)
        self.pending &= ~reset
        self.kicks.masked_fill_(reset, 0)
        self.p_sum.masked_fill_(reset, 0)
        valid = (w.t > 0) & (prev is not None)
        kicked = (w.kicked & valid) if w.kicked is not None else torch.zeros_like(valid)
        self.kicked = kicked
        was_pending = self.pending
        replaced = was_pending & kicked
        progress = signals.goal_progress(w.ball_pos, w.field_length)
        before = prev if prev is not None else w
        origin = w.kick_origin if w.kick_origin is not None else before.ball_pos
        launch = signals.goal_progress(origin, w.field_length)
        # Credit any movement before the execution substep exactly once.
        before_launch = torch.where(kicked, launch, progress)
        delta = before_launch - signals.goal_progress(before.ball_pos, before.field_length)
        self.progress = torch.where(valid & ~was_pending, delta, 0)
        self.payout = torch.where(replaced, self.expected(launch), 0)

        speed = signals.estimated_ball_speed(w)
        if w.kick_target is not None:
            opponents = w.kick_opponents if w.kick_opponents is not None else before.opp_pose[..., :2]
            chance = signals.arrival_chance(origin, w.kick_target, opponents, w.opp_active, speed, cfg)
            self.p = torch.where(kicked, chance, self.p)
            self.start = torch.where(kicked, launch, self.start)
            self.target = torch.where(kicked[:, None], w.kick_target, self.target)
        self.kicks += kicked
        self.p_sum += torch.where(kicked, self.p, 0)
        self.mean_p = torch.where(self.kicks > 0, self.p_sum / self.kicks.clamp_min(1), torch.nan)

        flight = was_pending | kicked
        goal = w.goal != 0
        out = signals.ball_out(w)
        self.out = flight & out
        changed_owner = (w.owner_team != before.owner_team) | (w.owner_robot != before.owner_robot)
        self.intercepted = flight & ~out & ~goal & (w.owner_team == 1) & changed_owner
        received = (w.owner_team == 0) & changed_owner
        at_target = (w.ball_pos - self.target).norm(dim=1) <= cfg.arrive_radius
        settled = received | at_target | ((speed < cfg.rest_speed) & ~kicked)
        timeout = w.timeout if w.timeout is not None else False
        arrived = flight & ~self.out & ~self.intercepted & (goal | timeout | (w.ball_in_field & settled))
        self.arrived = arrived.float() + replaced
        resolved = self.out | self.intercepted | arrived
        self.payout += torch.where(self.out, cfg.c_loss, torch.where(resolved, self.expected(progress), 0))
        self.pending = flight & ~resolved
        self.loss = valid & ~resolved & (signals.possession_lost(w) | (out & before.ball_in_field))
        return self

    def expected(self, end):
        # Realized progress keeps P telescoping. Only the loss risk uses the lane model.
        return end - self.start + (1 - self.p) * self.cfg.c_loss


CONFIG = MidfieldConfig()
PASSES = Passes(CONFIG)
REWARDS = [
    Reward("goal", signals.goals_for, CONFIG.w_goal),
    Reward("conceded", signals.goals_against, -CONFIG.w_conceded),
    Reward("progress", lambda w: PASSES.update(w).progress, CONFIG.w_progress),
    Reward("pass", lambda w: PASSES.update(w).payout, CONFIG.w_pass),
    Reward("lose_ball", lambda w: PASSES.update(w).loss, CONFIG.c_loss),
]
METRICS = [
    Metric("passes", lambda w: PASSES.update(w).kicked, "sum"),
    Metric("passes_arrived", lambda w: PASSES.update(w).arrived, "sum"),
    Metric("passes_intercepted", lambda w: PASSES.update(w).intercepted, "sum"),
    Metric("passes_out", lambda w: PASSES.update(w).out, "sum"),
    Metric("mean_p_at_kick", lambda w: PASSES.update(w).mean_p, "last"),
]
