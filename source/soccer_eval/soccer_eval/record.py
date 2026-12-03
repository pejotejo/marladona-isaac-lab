import json
from dataclasses import fields, replace
from pathlib import Path
from statistics import fmean, pstdev

import torch

from .scenario import IDLE, Bot, Checkpoint, OneOf, Scripted, SelfPlay
from .signals import EVENTS

SCHEMA = "soccer_eval.episode/1"


def control_name(control):
    if isinstance(control, Bot):
        return "bot:" + control.role
    if isinstance(control, Scripted):
        return "scripted:" + control.fn.__name__
    if isinstance(control, Checkpoint):
        return "checkpoint:" + str(control.path)
    if isinstance(control, SelfPlay):
        return "selfplay"
    if isinstance(control, OneOf):
        return "one_of(" + ", ".join(map(control_name, control.controls)) + ")"
    return control


def rounded(value):
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 3)


def cpu_snapshot(world):
    """Copy the batch and its pre-transition state before indexing individual matches."""
    tensors = {f.name: value.cpu() for f in fields(world)
               if isinstance(value := getattr(world, f.name), torch.Tensor)}
    return replace(world, **tensors, prev=cpu_snapshot(world.prev) if world.prev else None)


# The learner's turn per step: rad/s commands, and 0/1 flags for the kick controller and ball contact.
TRACE = ("turn_requested", "turn_applied", "kick_control", "kick_request", "strike", "touch")


class Replay:
    def __init__(self, policy, checkpoint, scenario, episode, seed, weights, world, index):
        self.index = index
        self.robots = [
            {"team": team, "index": i, "control": control_name(robot.control)}
            for team, roster in (("own", scenario.own), ("opp", scenario.opp))
            for i, robot in enumerate(roster)
            if robot.control != IDLE
        ]
        self.frames = {
            "t": [],
            "ball": [],
            "robots": [],
            "owner": [],
            "reward": {k: [] for k in weights},
            "events": [],
            "trace": {k: [] for k in TRACE},
        }
        self.data = {
            "schema": SCHEMA,
            "policy": policy,
            "checkpoint": checkpoint,
            "scenario": scenario.name,
            "episode": episode,
            "seed": seed,
            "dt": world.dt,
            "reward_weights": weights,
            "robots": self.robots,
            "field": {
                k: rounded(v[index].item())
                for k, v in (
                    ("length", world.field_length),
                    ("width", world.field_width),
                    ("goal_width", world.goal_width),
                )
            },
            "frames": self.frames,
        }
        self.append(world, {})

    def append(self, world, rewards, events=None, diagnostics=None, trace=None):
        i = self.index
        t = round(world.t[i].item(), 3)
        f = self.frames
        f["t"].append(t)
        f["ball"].append(rounded(world.ball_pos[i].tolist()))
        poses = {"own": world.own_pose[i], "opp": world.opp_pose[i]}
        f["robots"].append(rounded(torch.stack([poses[r["team"]][r["index"]] for r in self.robots]).tolist()))
        team, slot = world.owner_team[i].item(), world.owner_robot[i].item()
        owner = next(
            (j for j, r in enumerate(self.robots) if team == int(r["team"] == "opp") and slot == r["index"]),
            -1,
        )
        f["owner"].append(owner)
        for key, values in f["reward"].items():
            values.append(rounded(rewards[key][i].item()) if rewards else 0.0)
        for key, values in f["trace"].items():
            values.append(rounded(float(trace[key][i])) if trace else 0.0)
        if world.prev:
            if events is None:
                events = {name: fn(world) for name, fn in EVENTS.items()}
            for name, hits in events.items():
                if hits[i]:
                    f["events"].append({"t": t, "type": name})
        if world.kicked is not None and world.kicked[i]:  # The learner struck the ball: where it aimed.
            f["events"].append({"t": t, "type": "kick_target", "origin": rounded(world.kick_origin[i, :2].tolist()),
                                "target": rounded(world.kick_target[i, :2].tolist())})
        for name, values in (diagnostics or {}).items():  # Reward diagnostics, logged on the steps they are nonzero.
            if value := values[i].item():
                f["events"].append({"t": t, "type": name, "value": rounded(value)})

    def finish(self, reason, metrics):
        return dict(self.data, end_reason=reason,
                    metrics={k: rounded(v) if v is not None else None for k, v in metrics.items()})


def write_episode(directory, episode):
    path = Path(directory) / "episodes" / episode["scenario"] / f"{episode['episode']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(episode, allow_nan=False, separators=(",", ":")) + "\n")
    return path


def read_episode(path):
    episode = json.loads(Path(path).read_text())
    if episode["schema"] != SCHEMA:
        raise ValueError(f"Unsupported replay schema in {path}")
    return episode


def summarize(episodes):
    grouped = {}
    for ep in episodes:
        grouped.setdefault(ep["scenario"], []).append(ep)
    result = {}
    for scenario, rows in grouped.items():
        stats = {}
        keys = rows[0]["metrics"]
        columns = {k: [r["metrics"][k] for r in rows if r["metrics"][k] is not None] for k in keys}
        for reason in sorted({r["end_reason"] for r in rows}):
            columns["end_reason/" + reason] = [float(r["end_reason"] == reason) for r in rows]
        for k, values in columns.items():
            stats[k] = {
                "mean": fmean(values) if values else None,
                "std": pstdev(values) if values else None,
                "n": len(values),
            }
        result[scenario] = stats
    return result


def markdown(summaries):
    def row(label, cells):
        return "| " + " | ".join([label, *cells]) + " |"

    lines = []
    for scenario in dict.fromkeys(name for summary in summaries.values() for name in summary):
        columns = [summary.get(scenario, {}) for summary in summaries.values()]
        counts = [max((s["n"] for s in col.values()), default=0) for col in columns]
        headers = [f"{run} (n={n})" for run, n in zip(summaries, counts)]
        lines.extend([f"## {scenario}", "", row("Metric", headers),
                      "|---|" + "---:|" * len(columns)])
        keys = dict.fromkeys(key for col in columns for key in col)
        reasons = [key for key in keys if key.startswith("end_reason/")]
        for key in keys:
            if key in reasons:
                continue
            cells = []
            for col, n in zip(columns, counts):
                stat = col.get(key)
                cell = "—"
                if stat and stat["mean"] is not None:
                    cell = f"{stat['mean']:.3g} ± {stat['std']:.3g}"
                    if stat["n"] != n:
                        cell += f" (n={stat['n']})"
                cells.append(cell)
            lines.append(row(key, cells))
        cells = []
        for col, n in zip(columns, counts):
            parts = []
            for key in reasons:
                count = round(col[key]["mean"] * n) if key in col else 0
                parts.append(f"{key.removeprefix('end_reason/')} {count}/{n}")
            cells.append(", ".join(parts) if col else "—")
        lines.extend([row("End reasons", cells), ""])
    return "\n".join(lines)


def write_summary(directory, episodes):
    summary = summarize(episodes)
    (directory / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    (directory / "summary.md").write_text(markdown({directory.name: summary}))
