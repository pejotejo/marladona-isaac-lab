from dataclasses import replace

import torch
from soccer_eval.signals import arrival_chance

from .reward_checks import Step, comparisons, worlds
from .rewards import MidfieldConfig, Passes


def test_arrival_chance():
    ball = torch.zeros(4, 2)
    target = torch.tensor([[2.0, 0.0]]).expand_as(ball)
    opp = torch.tensor([[[0.1, y]] for y in (0.0, 0.0, 0.1, 0.4)])
    active = torch.tensor([[False], [True], [True], [True]])
    p = arrival_chance(ball, target, opp, active, torch.ones(4), MidfieldConfig())
    assert p[0] == 1 and p[1] == 0 and p[1] < p[2] < p[3]


def test_reward_pairs():
    for name, a, b in comparisons():
        assert a > b, (name, a, b)


def test_blocked_retreat_then_carry_back_nets_only_the_risk_charge():
    # A risky back pass plus the carry back must not earn, whatever c_loss is.
    retreat = [
        Step((2, 0), 0), Step((1.7, 0), kick=(-2, 0)), Step((-2, 0), 1),
        Step((-1, 0), 1), Step((0, 0), 1), Step((1, 0), 0), Step((2, 0), 0),
    ]
    blocker = (((0, 0.15),), ((0, 0.15),))
    for c_loss in (-0.1, -1.0, -6.0):
        cfg = MidfieldConfig(c_loss=c_loss)
        state, total, p = Passes(cfg), torch.zeros(2), None
        for w in worlds(retreat, retreat, blocker):
            state.update(w)
            total += state.progress + state.payout + cfg.c_loss * state.loss
            p = state.p.clone() if state.kicked.any() else p
        assert 0 < p[0] < 1
        torch.testing.assert_close(total, (1 - p) * c_loss)


def test_resolution_replacement_timeout_and_resume():
    path = [
        Step((0, 0), 0), Step((0.2, 0), kick=(2, 0)),
        Step((0.6, 0), kick=(2, 1)), Step((1, 0), timeout=True), Step((1.1, 0)),
    ]
    state = Passes(MidfieldConfig())
    actual = []
    for w in worlds(path, path):
        first = state.update(w)
        actual.append([first.progress[0].item(), first.payout[0].item(), first.arrived[0].item()])
        state.update(w)
    torch.testing.assert_close(torch.tensor(actual), torch.tensor([
        [0., 0., 0.], [0., 0., 0.], [0., 0.2, 1.], [0., 0.8, 1.], [0.1, 0., 0.],
    ]))
    assert state.kicks.tolist() == [2, 2]


def test_asynchronous_reset_and_rest_use_positions():
    path = [Step((0, 0), 0), Step((0.2, 0), kick=(2, 0)), Step((0.2, 0))]
    start, kick, stop = worlds(path, path)
    state = Passes(MidfieldConfig())
    state.update(start)
    state.update(kick)
    stop.prev = replace(stop.prev, t=torch.tensor([0.0, 0.1]))
    stop.ball_vel[:] = 100
    state.update(stop)
    assert state.arrived.tolist() == [0, 1]
    torch.testing.assert_close(state.payout, torch.tensor([0., 0.2]))
    assert state.kicks.tolist() == [0, 1]


def test_terminal_kick_and_loss_only_once():
    path = [Step((0, 0), 0), Step((0.2, 0), kick=(2, 0)), Step((0.4, 0), 2)]
    out = [Step((0, 1.9), 0), Step((0.2, 2.1), kick=(1, 2)), Step((0.4, 2.2))]
    state = Passes(MidfieldConfig())
    rows = []
    for w in worlds(path, out):
        state.update(w)
        rows.append((state.intercepted.tolist(), state.out.tolist(), state.loss.tolist(), state.payout.tolist()))
    assert rows[1][1] == [False, True] and rows[1][3][1] == state.cfg.c_loss
    assert rows[2][0] == [True, False]
    assert all(loss == [False, False] for _, _, loss, _ in rows)
