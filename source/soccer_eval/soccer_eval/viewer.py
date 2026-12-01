"""Write evaluation episodes as selectable recordings in one Rerun file."""

import json
import os
import socket
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import quote, urlsplit

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from .record import read_episode

TEAM_COLORS = {"own": [70, 150, 255], "opp": [255, 110, 90]}
INK, MUTED, RULE = [36, 55, 66], [110, 124, 132], [176, 186, 192]
POS, NEG = [16, 128, 92], [196, 62, 40]  # Reward sign, in every panel.


def _blueprint(field):
    x, y = field["length"] / 2 + 0.3, field["width"] / 2 + 0.3
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(
                    name="Pitch", origin="/pitch", background=[27, 85, 58],
                    visual_bounds=rrb.VisualBounds2D(x_range=[-x, x], y_range=[-y, y]),
                ),
                rrb.Spatial2DView(
                    name="Rewards", origin="/rewards", background=[244, 246, 247],
                    visual_bounds=rrb.VisualBounds2D(x_range=[0, 500], y_range=[0, 420]),
                ),
                column_shares=[3, 2],
            ),
            rrb.Tabs(
                rrb.TimeSeriesView(name="Cumulative reward", origin="/reward_cum"),
                rrb.TimeSeriesView(name="Step reward", origin="/reward"),
                active_tab="Cumulative reward",
            ),
            row_shares=[2, 1],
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
    learner = [r["control"] == "learner" for r in robots]
    # L = learner, T = teammate, O = opponent.
    labels = ["L" if mine else f"{'T' if r['team'] == 'own' else 'O'}{r['index']}" for r, mine in zip(robots, learner, strict=True)]
    for i, t in enumerate(frames["t"]):
        rec.set_time("t", duration=t)
        poses = np.asarray(frames["robots"][i])
        positions, yaw = poses[:, :2], poses[:, 2]
        rec.log("pitch/learner", rr.Points2D(positions[learner], colors=[255, 255, 255], radii=0.135, draw_order=29))
        rec.log("pitch/robots", rr.Points2D(positions, colors=colors, radii=0.1, draw_order=30))
        rec.log("pitch/headings", rr.Arrows2D(
            origins=positions, vectors=0.3 * np.column_stack((np.cos(yaw), np.sin(yaw))),
            colors=[255, 255, 255], radii=0.022, draw_order=31,
        ))
        # Text in team colour is unreadable on its own chip; ink tags sit just past the robot.
        rec.log("pitch/tags", rr.Points2D(
            positions + [0.13, -0.32], radii=0, colors=INK, labels=labels, show_labels=True, draw_order=32,
        ))
        rec.log("pitch/ball", rr.Points2D([ball[i]], colors=[255, 215, 72], radii=0.045, draw_order=40))
        rec.log(
            "pitch/trail", rr.LineStrips2D([ball[max(0, i - 7) : i + 1]], colors=[237, 199, 98], radii=0.012)
        )


def _strips(rec, path, times, start, end, radius, order, values):
    """One strip per frame from start to end, coloured by the sign of values."""
    rec.log(path, rr.LineStrips2D.from_fields(radii=radius, draw_order=order), static=True)
    rec.send_columns(path, indexes=times, columns=rr.LineStrips2D.columns(
        strips=np.stack((start, end), axis=1), colors=_signed(values),
    ))


def _signed(values):
    return np.where(values[:, None] < 0, NEG, np.where(values[:, None] > 0, POS, MUTED)).astype(np.uint8)


def _symlog(values, peak):
    # Spans three decades below the peak, so tiny and huge steps both move the needle.
    eps = (peak or 1) / 1000
    return np.sign(values) * np.log1p(np.abs(values) / eps) / np.log1p((peak or 1) / eps)


STEP_X, CUM_X, HALF = 228, 420, 55  # Gauge centres and half width in panel units.


def _rewards(rec, frames, weights):
    times = [rr.TimeColumn("t", duration=frames["t"])]
    rows = []
    total = np.zeros(len(frames["t"]))
    for name, values in frames["reward"].items():
        values = np.asarray(values)
        total += values
        path = "terms/total" if name == "total" else rr.escape_entity_path_part(name)
        rows.append((f"{name} ×{weights[name]:g}", path, values, np.cumsum(values)))
    rows.sort(key=lambda row: abs(row[3][-1]), reverse=True)
    rows.append(("TOTAL", "total", total, np.cumsum(total)))
    step_peak = max(np.abs(row[2]).max() for row in rows)
    cum_peak = max(np.abs(row[3]).max() for row in rows) or 1

    ys = 52 + 52 * np.arange(len(rows))
    rec.log("rewards/headings", rr.Points2D(
        [[60, 12], [145, 12], [STEP_X, 12], [328, 12], [CUM_X, 12]], radii=0, colors=MUTED, show_labels=True,
        labels=["term × weight", "step", "step  −  0  +", "cumulative", "cumulative  −  0  +"],
    ), static=True)
    rec.log("rewards/names", rr.Points2D(
        [[60, y] for y in ys], radii=0, colors=INK, labels=[row[0] for row in rows], show_labels=True,
    ), static=True)
    key = ys[-1] + 44
    rec.log("rewards/key", rr.Points2D(
        [[250, key]], radii=0, colors=MUTED, show_labels=True,
        labels=["needle: step, shared log scale  ·  bar: cumulative, shared linear scale"],
    ), static=True)
    rec.log("rewards/rule", rr.LineStrips2D([[[10, ys[-1] - 18], [490, ys[-1] - 18]]], colors=RULE, radii=0.6),
            static=True)
    for (_, path, step, running), y in zip(rows, ys, strict=True):
        rec.send_columns(f"reward/{path}", indexes=times, columns=rr.Scalars.columns(scalars=step))
        rec.send_columns(f"reward_cum/{path}", indexes=times, columns=rr.Scalars.columns(scalars=running))
        row = f"rewards/{path}"
        rec.log(f"{row}/values", rr.Points2D([[145, y], [328, y]], radii=0, show_labels=True), static=True)
        values = np.column_stack((step, running)).ravel()
        rec.send_columns(f"{row}/values", indexes=times, columns=rr.Points2D.columns(
            labels=[f"{v:+.3f}" if v else "0.000" for v in values], colors=_signed(values),
        ).partition([2] * len(step)))
        y += 11  # Point labels sit below their anchor.
        rec.log(f"{row}/axis", rr.LineStrips2D(
            [[[x - HALF, y], [x + HALF, y]] for x in (STEP_X, CUM_X)]
            + [[[x, y - 11], [x, y + 11]] for x in (STEP_X, CUM_X)],
            colors=RULE, radii=0.8, draw_order=0,
        ), static=True)
        n = len(step)
        swing = np.column_stack((STEP_X + HALF * _symlog(step, step_peak), np.full(n, y)))
        _strips(rec, f"{row}/arm", times, np.tile([STEP_X, y], (n, 1)), swing, 1.0, 1, step)
        _strips(rec, f"{row}/step", times, swing - [0, 9], swing + [0, 9], 2.2, 2, step)
        bar = np.column_stack((CUM_X + HALF * running / cum_peak, np.full(n, y)))
        _strips(rec, f"{row}/cumulative", times, np.tile([CUM_X, y], (n, 1)), bar, 6, 1, running)
    for root in ("reward", "reward_cum"):
        rec.log(f"{root}/total", rr.SeriesLines(colors=INK, widths=2.5), static=True)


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
                _record(ep, run or ep["policy"], part, None if recordings else _blueprint(ep["field"]))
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
    with ThreadingHTTPServer(("", free_port(9877)), _ViewerRedirect) as server:
        server.grpc = free_port(9876)
        server.web = free_port(0)
        while server.web == server.grpc:
            server.web = free_port(0)
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            print(f"Replay: {replay}\nOpen http://{host}:{server.server_port}/", flush=True)
            subprocess.run([sys.executable, "-m", "rerun", "--serve-web", "--web-viewer-port",
                            str(server.web), "--port", str(server.grpc), replay], check=True)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            thread.join()


class _ViewerRedirect(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            host = urlsplit("//" + self.headers.get("Host", "")).hostname
            if not host or any(c.isspace() for c in host):
                raise ValueError
        except ValueError:
            self.send_error(400, "Invalid Host")
            return
        if ":" in host:
            host = f"[{host}]"
        data = quote(f"rerun+http://{host}:{self.server.grpc}/proxy", safe="")
        self.send_response(302)
        self.send_header("Location", f"http://{host}:{self.server.web}/?url={data}")
        self.end_headers()

    do_HEAD = do_GET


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
