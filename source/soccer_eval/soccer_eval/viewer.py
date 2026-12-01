"""Write evaluation episodes as selectable recordings in one Rerun file."""

import json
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
            rrb.Horizontal(
                rrb.Spatial2DView(name="Pitch", origin="/pitch", background=[27, 85, 58]),
                rrb.TextDocumentView(name="Rewards", origin="/rewards"),
                column_shares=[3, 2],
            ),
            rrb.Tabs(
                rrb.TimeSeriesView(name="Cumulative reward", origin="/reward_cum"),
                rrb.TimeSeriesView(name="Step reward", origin="/reward"),
                active_tab="Cumulative reward",
            ),
            row_shares=[3, 1],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline="t"),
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


def _rewards(rec, frames, weights):
    times = [rr.TimeColumn("t", duration=frames["t"])]
    steps = frames["reward"]
    cumulative = {name: np.cumsum(values) for name, values in steps.items()}
    total = sum(steps.values(), start=np.zeros(len(frames["t"])))
    for name, values in steps.items():
        path = "terms/total" if name == "total" else rr.escape_entity_path_part(name)
        rec.send_columns(f"reward/{path}", indexes=times, columns=rr.Scalars.columns(scalars=values))
        rec.send_columns(f"reward_cum/{path}", indexes=times, columns=rr.Scalars.columns(scalars=cumulative[name]))
    total_cum = np.cumsum(total)
    rec.send_columns("reward/total", indexes=times, columns=rr.Scalars.columns(scalars=total))
    rec.send_columns("reward_cum/total", indexes=times, columns=rr.Scalars.columns(scalars=total_cum))

    documents = []
    for i in range(len(total)):
        order = sorted(steps, key=lambda name: abs(cumulative[name][i]), reverse=True)
        peak = abs(cumulative[order[0]][i]) if order else 0
        rows = ["| Term | Step | Cumulative | |", "|---|---:|---:|---|"]
        for name in order:
            value, running = steps[name][i], cumulative[name][i]
            length = round(12 * abs(running) / peak) if peak else 0
            bar = ("□" if running < 0 else "■") * length
            step = f"**{value:+.3f}**" if value else "0"
            rows.append(f"| {name} ×{weights[name]:g} | {step} | {running:.3f} | {bar} |")
        rows.append(f"| **TOTAL** | **{total[i]:.3f}** | **{total_cum[i]:.3f}** | |")
        documents.append("\n".join(rows))
    rec.send_columns(
        "rewards", indexes=times,
        columns=rr.TextDocument.columns(text=documents, media_type=["text/markdown"] * len(documents)),
    )


def _record(ep, run, path, blueprint):
    rec = rr.RecordingStream("soccer_eval")
    rec.save(path, default_blueprint=blueprint)
    try:
        name = f"{run}/{ep['checkpoint']}/{ep['scenario']}/ep{ep['episode']}"
        rec.send_recording_name(name)
        _pitch(rec, ep["field"])
        _play(rec, ep["frames"], ep["robots"])
        _rewards(rec, ep["frames"], ep["reward_weights"])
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
    host = os.environ.get("SOCCER_EVAL_HOST") or tailscale_name() or socket.gethostname()
    web, grpc = free_port(9877), free_port(9876)  # not 9090: Cockpit often owns it
    data = quote(f"rerun+http://{host}:{grpc}/proxy", safe="")
    print(f"Replay: {replay}\nOpen http://{host}:{web}/?url={data}  (Ctrl+C stops the server)", flush=True)
    command = [sys.executable, "-m", "rerun", "--web-viewer", "--web-viewer-port", str(web), "--port", str(grpc)]
    subprocess.run([*command, replay], check=True)


def tailscale_name() -> str | None:
    """This machine's Tailscale DNS name (e.g. host.tailnet.ts.net), or None without Tailscale."""
    try:
        status = subprocess.run(["tailscale", "status", "--json"], check=True, capture_output=True, text=True, timeout=5)
        return json.loads(status.stdout)["Self"]["DNSName"].rstrip(".") or None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return None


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
