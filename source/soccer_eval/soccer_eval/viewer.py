"""Write evaluation episodes as selectable recordings in one Rerun file."""

import os
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from .record import read_episode

TEAM_COLORS = {"own": [80, 175, 255], "opp": [255, 115, 100]}


def _blueprint():
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Tabs(
                rrb.Spatial2DView(name="Pitch", origin="/pitch", background=[27, 85, 58]),
                rrb.TextLogView(name="Events", origin="/events"),
                rrb.TextDocumentView(name="Episode", origin="/episode"),
                active_tab="Pitch",
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(name="Step reward", origin="/reward"),
                rrb.TimeSeriesView(name="Cumulative reward", origin="/reward_cum"),
            ),
            row_shares=[2, 1],
        ),
        rrb.TimePanel(timeline="t"),
    )


def _pitch(rec, field):
    x, y = field["length"] / 2, field["width"] / 2
    g = field["goal_width"] / 2
    lines = [[[-x, -y], [x, -y], [x, y], [-x, y], [-x, -y]], [[0, -y], [0, y]]]
    rec.log("pitch/field", rr.LineStrips2D(lines, colors=[220, 230, 220], radii=0.012), static=True)
    for team, side in (("own", -1), ("opp", 1)):
        goal = [[side * x, -g], [side * (x + 0.12), -g], [side * (x + 0.12), g], [side * x, g]]
        rec.log(
            f"pitch/goals/{team}",
            rr.LineStrips2D([goal], colors=TEAM_COLORS[team], radii=0.02),
            static=True,
        )


def _play(rec, frames, robots):
    ball = frames["ball"]
    colors = [TEAM_COLORS[r["team"]] for r in robots]
    names = [
        f"{r['team']} {r['index']}" + (" (learner)" if r["control"] == "learner" else "") for r in robots
    ]
    for i, t in enumerate(frames["t"]):
        rec.set_time("t", duration=t)
        poses = np.asarray(frames["robots"][i])
        positions, yaw = poses[:, :2], poses[:, 2]
        vectors = 0.24 * np.column_stack((np.cos(yaw), np.sin(yaw)))
        owner = frames["owner"][i]
        labels = [name + (" • ball" if j == owner else "") for j, name in enumerate(names)]
        rec.log(
            "pitch/robots", rr.Points2D(positions, colors=colors, radii=0.1, labels=labels, show_labels=True)
        )
        rec.log(
            "pitch/headings",
            rr.Arrows2D(origins=positions, vectors=vectors, colors=colors, radii=0.014, draw_order=31),
        )
        rec.log("pitch/ball", rr.Points2D([ball[i]], colors=[255, 215, 72], radii=0.045, draw_order=40))
        rec.log(
            "pitch/trail", rr.LineStrips2D([ball[max(0, i - 7) : i + 1]], colors=[237, 199, 98], radii=0.012)
        )


def _rewards(rec, frames):
    times = [rr.TimeColumn("t", duration=frames["t"])]
    total = np.zeros(len(frames["t"]))
    series = {}
    for term, values in frames["reward"].items():
        name = rr.escape_entity_path_part(term)
        series["terms/total" if name == "total" else name] = values
        total += values
    series["total"] = total
    for name, values in series.items():
        rec.send_columns(f"reward/{name}", indexes=times, columns=rr.Scalars.columns(scalars=values))
        rec.send_columns(
            f"reward_cum/{name}", indexes=times, columns=rr.Scalars.columns(scalars=np.cumsum(values))
        )


def _record(ep, run, path, blueprint):
    rec = rr.RecordingStream("soccer_eval")
    rec.save(path, default_blueprint=blueprint)
    try:
        name = f"{run}/{ep['checkpoint']}/{ep['scenario']}/ep{ep['episode']}"
        rec.send_recording_name(name)
        metrics = [f"- {key}: {value}" for key, value in ep["metrics"].items()]
        summary = "\n".join([f"# {name}", "", f"End reason: {ep['end_reason']}", "", *metrics])
        rec.log("episode", rr.TextDocument(summary, media_type="text/markdown"), static=True)
        _pitch(rec, ep["field"])
        _play(rec, ep["frames"], ep["robots"])
        _rewards(rec, ep["frames"])
        for event in ep["frames"]["events"]:
            rec.set_time("t", duration=event["t"])
            rec.log("events", rr.TextLog(event["type"]))
    finally:
        rec.disconnect()


def build(eval_dirs: list[Path], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        recordings = []
        for directory in eval_dirs:
            run = next((p.parent.name for p in directory.resolve().parents if p.name == "eval"), None)
            for path in sorted(directory.glob("episodes/*/*.json")):
                ep = read_episode(path)
                part = Path(tmp) / f"{len(recordings)}.rrd"
                _record(ep, run or ep["policy"], part, None if recordings else _blueprint())
                recordings.append(part)
        if not recordings:
            raise ValueError("No episode JSON files found in the selected evaluation directories")
        replay = recordings[0]
        if len(recordings) > 1:
            replay = Path(tmp) / "merged.rrd"
            subprocess.run(
                [sys.executable, "-m", "rerun", "rrd", "merge", *recordings, "-o", replay],
                check=True,
                env={**os.environ, "RUST_LOG": "warn"},
            )
        replay.replace(out)
    return out


def expand(dirs: list[Path]) -> list[Path]:
    """Accept eval dirs or run dirs; a run dir stands for all of its evaluations."""
    result = []
    for d in dirs:
        result += sorted(p for p in (d / "eval").iterdir() if p.is_dir()) if (d / "eval").is_dir() else [d]
    if not any(any(d.glob("episodes/*/*.json")) for d in result):
        raise ValueError(f"No evaluations found in {', '.join(map(str, dirs))}. Run `subpolicies eval` first.")
    return result


def show(dirs: list[Path]):
    """Serve the replay in rerun's web viewer (headless; reachable from other machines, e.g. via Tailscale)."""
    eval_dirs = expand(dirs)
    out = dirs[0] / "replay.rrd" if len(eval_dirs) > 1 else eval_dirs[0] / "replay.rrd"
    replay = build(eval_dirs, out)
    host = os.environ.get("SOCCER_EVAL_HOST", socket.gethostname())
    web, grpc = free_port(9090), free_port(9876)
    data = quote(f"rerun+http://{host}:{grpc}/proxy", safe="")
    print(f"Replay: {replay}\nOpen http://{host}:{web}/?url={data}  (Ctrl+C stops the server)", flush=True)
    command = [sys.executable, "-m", "rerun", "--web-viewer", "--web-viewer-port", str(web), "--port", str(grpc)]
    subprocess.run([*command, replay], check=True)


def free_port(preferred: int) -> int:
    """The preferred port if it is free, otherwise any free one."""
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("No free port")
