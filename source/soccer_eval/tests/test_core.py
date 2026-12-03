from dataclasses import replace
from math import pi

import pytest
import torch
from soccer_eval import signals
from soccer_eval.behaviors import Command, command_actions
from soccer_eval.metrics import DEFAULT_METRICS, Metric
from soccer_eval.record import Replay, markdown, read_episode, summarize, write_episode
from soccer_eval.rewards import Reward
from soccer_eval.scenario import (
    Bot,
    Curriculum,
    FastSAC,
    PolicySpec,
    Robot,
    Scenario,
    Stage,
)
from soccer_eval.spawn import Box, NearBall, NearRobot, Point, sample_spawn
from soccer_eval.tracker import EpisodeTracker
from soccer_eval.world import World, last_owner

from subpolicies.defense.rewards import REWARD as DEFENSE_REWARD
from subpolicies.positioning.rewards import received


def snapshot():
    xy = torch.tensor([[0.5, 0.1], [-0.5, 0.2]])
    pose = torch.cat((xy, torch.zeros(2, 1)), 1)[:, None]
    team = torch.tensor([0, -1])
    active = torch.ones(2, 1, dtype=torch.bool)
    return World(
        0.1,
        torch.zeros(2),
        xy,
        xy * 0,
        pose,
        xy[:, None] * 0,
        -pose,
        xy[:, None] * 0,
        active,
        active,
        team,
        team.clone(),
        team.clone(),
        team.clone(),
        torch.zeros_like(team),
        active[:, 0],
        torch.full((2,), 6.0),
        torch.full((2,), 4.0),
        torch.full((2,), 1.0),
    )


def test_opponent_frame_and_events():
    initial = snapshot()
    w = replace(
        initial, owner_team=torch.tensor([1, 0]), last_owner_team=torch.tensor([1, 0]), prev=initial
    )
    opp = w.mirrored()
    torch.testing.assert_close(opp.own_pose[..., :2], -w.opp_pose[..., :2])
    torch.testing.assert_close(opp.ball_pos, -w.ball_pos)
    torch.testing.assert_close(opp.mirrored().own_pose, w.own_pose, atol=1e-6, rtol=0)
    assert signals.possession_lost(w).tolist() == [True, False]
    assert signals.possession_gained(opp).tolist() == [True, False]
    reward = Reward(lambda w, memory: {"lost": signals.possession_lost(w), "seen": w.t + 1}, {"lost": -2.0})
    terms, diagnostics = reward(w, {})
    assert sum(terms.values()).tolist() == [-2.0, 0.0] and diagnostics["seen"].tolist() == [1.0, 1.0]


def test_region_units_and_parking():
    s = Scenario("spawn", Box((-0.2, 0.2), (-0.1, 0.1)), [Robot(NearBall(0.2, 0.4))], [])
    size = torch.tensor([[6.0, 4.0]]).expand(128, 2)
    ball, poses, active, velocity = sample_spawn(s, size, 3)
    assert (ball.abs() <= torch.tensor([0.6, 0.2])).all()
    dist = (poses[:, 0, 0, :2] - ball).norm(dim=-1)
    assert ((dist >= 0.2) & (dist <= 0.4)).all()
    assert active.sum().item() == 128
    assert (poses[..., 1][~active].abs() > 2).all()
    assert velocity.count_nonzero() == 0


def test_terminal_metrics_and_replay(tmp_path):
    start = snapshot()
    w = replace(start, t=start.t + 0.1, ball_pos=start.ball_pos + 1, prev=start, kicked=torch.tensor([True, False]),
                kick_origin=start.ball_pos + 1, kick_target=torch.tensor([[3.0, 0.5], [0.0, 0.0]]))
    tracker = EpisodeTracker([*DEFAULT_METRICS, Metric("last_x", lambda s: s.ball_pos[:, 0], "last")])
    tracker.update(w, {"advance": torch.tensor([2.0, 3.0])}, {"kicks": torch.tensor([1.0, 0.0])})
    later = replace(w, t=w.t + 0.1, ball_pos=w.ball_pos + 0.5, prev=replace(w, prev=None),
                    kicked=torch.tensor([False, False]))
    tracker.update(later, {"advance": torch.tensor([1.0, 2.0])}, {"kicks": torch.tensor([1.0, 0.0])})
    first = tracker.finish([0])[0]
    assert first["reward/advance"] == 3 and first["ball_progress_m"] == 1.5 and first["kicks"] == 2
    assert first["possession_team"] == 1 and first["last_x"] == 2
    assert first["episode_length_s"] == pytest.approx(0.2)
    assert tracker.finish([1])[0]["time_to_first_touch_s"] is None
    s = Scenario("heldout", Point(0, 0), [Robot(Point(-0.1, 0))], [])
    replay = Replay("test", "model_1", s, 0, 7, {"advance": 2.0}, start, 0)
    replay.append(w, {"advance": torch.tensor([2.0, 3.0])})
    replay.append(later, {"advance": torch.tensor([1.0, 2.0])})
    ep = replay.finish("duration", first)
    path = write_episode(tmp_path, ep)
    assert read_episode(path) == ep
    assert ep["frames"]["owner"] == [0, 0, 0]
    kicks = [e for e in ep["frames"]["events"] if e["type"] == "kick_target"]  # Only where the learner struck.
    assert kicks == [{"t": pytest.approx(0.1), "type": "kick_target",
                      "origin": pytest.approx(w.kick_origin[0].tolist()), "target": [3.0, 0.5]}]
    assert sum(ep["frames"]["reward"]["advance"]) == ep["metrics"]["reward/advance"]
    summary = summarize([ep])
    assert summary["heldout"]["reward/advance"] == {"mean": 3, "std": 0, "n": 1}


def test_stage_boundary_and_heldout_names():
    s = Scenario("central", Point(0, 0), [Robot(Point(-0.1, 0))], [])
    other = replace(s, name="wide")
    curriculum = Curriculum([Stage({s: 0.7, other: 0.3}, 2), Stage({other: 1.0})])
    assert [curriculum.stages[0].finished(i, 0) for i in range(4)] == [False, False, True, True]
    with pytest.raises(ValueError, match="unique names"):
        PolicySpec(name="test", algorithm=FastSAC(), reward=Reward(lambda w, memory: {}, {}), train=curriculum, eval=[replace(s)])


def test_loose_ball_turnover_and_teammate_pass():
    start = snapshot()
    start = replace(
        start,
        owner_team=torch.tensor([0, 0]),
        last_owner_team=torch.tensor([0, 0]),
        last_owner_robot=torch.tensor([0, 0]),
    )
    prev = start
    for team, slot in (([-1, -1], [-1, -1]), ([1, 0], [0, 1])):
        owner, robot = torch.tensor(team), torch.tensor(slot)
        last_team, last_robot = last_owner(owner, robot, prev, start.t.bool())
        now = replace(
            start,
            owner_team=owner,
            owner_robot=robot,
            last_owner_team=last_team,
            last_owner_robot=last_robot,
            prev=prev,
        )
        assert signals.possession_lost(now).tolist() == [team[0] == 1, False]
        assert signals.possession_gained(now.mirrored()).tolist() == [team[0] == 1, False]
        assert now.last_owner_robot.tolist() == [0, max(0, slot[1])]
        prev = now
    reset = torch.tensor([True, False])
    last_team, last_robot = last_owner(torch.tensor([-1, -1]), torch.tensor([-1, -1]), prev, reset)
    assert last_team.tolist() == [-1, 0] and last_robot.tolist() == [-1, 1]


def test_receive_requires_flight_and_interception_includes_unclaimed_ball():
    w = snapshot()
    team = torch.tensor([0, 0])
    ego = replace(w, owner_team=team, owner_robot=team)
    passer = replace(w, owner_team=torch.tensor([-1, 0]), last_owner_team=team, last_owner_robot=team + 1)
    assert received(replace(ego, prev=passer)).tolist() == [True, False]
    intercepted = replace(ego, prev=replace(w, last_owner_team=torch.tensor([-1, 0])))
    assert DEFENSE_REWARD(intercepted, {})[0]["win_ball"].tolist() == [2.0, 0.0]


def test_command_frame_signs():
    w = snapshot()
    w.own_pose[:, 0] = torch.tensor([[0, 0, 0], [0, 0, pi / 2]])
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    cmd = Command(target, torch.tensor([0.5, 0.0]), torch.tensor([0.2, 0.4]), target)
    acts = command_actions(cmd, w, 0, [(1.0, -1.0), (1.0, -1.0), (2.0, -2.0)])
    torch.testing.assert_close(acts[:, :3], torch.tensor([[0.2, 0, 0.25], [0.0, -0.4, -pi / 4]]))
    torch.testing.assert_close(acts[:, 3:], torch.tensor([[0.0, -1 / 3, 0.0, 1.0]]).expand(2, 4))


def test_near_robot_sector_and_clearance():
    s = Scenario(
        "sector",
        Point(0, 0),
        [Robot(Point(-0.2, 0))],
        [
            Robot(NearRobot("own", 0, 0.3, 0.9, angle=(-0.9, 0.9), min_gap=0.35), control=Bot("player")),
        ],
    )
    ball, poses, _, _ = sample_spawn(s, torch.tensor([[6.0, 4.0]]).expand(128, 2), 1)
    delta = poses[:, 1, 0, :2] - poses[:, 0, 0, :2]
    assert ((delta.norm(dim=1) >= 0.35) & (delta.norm(dim=1) <= 0.9)).all()
    assert (torch.atan2(delta[:, 1], delta[:, 0]).abs() <= 0.9).all()
    assert ((poses[:, 1, 0, :2] - ball).norm(dim=1) >= 0.35).all()


def test_report_compares_runs_by_scenario():
    def episode(reason, touch):
        return {"scenario": "wide", "metrics": {"touch": touch}, "end_reason": reason}

    first = summarize([episode("duration", None), episode("duration", 1.2345)])
    second = summarize([episode("goal", 0.5)])
    table = markdown({"before": first, "after": second})
    assert "| Metric | before (n=2) | after (n=1) |" in table
    assert "| touch | 1.23 ± 0 (n=1) | 0.5 ± 0 |" in table
    assert "| End reasons | duration 2/2, goal 0/2 | duration 0/1, goal 1/1 |" in table
