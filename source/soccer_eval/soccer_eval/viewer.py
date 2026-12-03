"""Write evaluation episodes as selectable recordings in one Rerun file."""

import os
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from .record import read_episode
from .serve import serve, tailscale_name

TEAM_COLORS = {"own": [70, 150, 255], "opp": [255, 110, 90]}
# Mid tones: Rerun draws labels on theme-coloured chips, so text must read on light and dark alike.
TEXT, MUTED, RULE = [118, 128, 136], [128, 136, 142], [128, 136, 142]
POS, NEG = [40, 170, 110], [232, 92, 70]  # Reward sign, in every panel.
# Reward panel layout in panel units; Rerun fits the view to the content.
NAME_X, VALUE_X, GAUGE_X, HALF, ROW = 50, 140, 255, 75, 16
# Chart line per term (Tableau 10 without red/green, which mean reward sign); same in both tabs.
SERIES = [[78, 121, 167], [242, 142, 43], [176, 122, 161], [118, 183, 178], [237, 201, 72],
          [156, 117, 95], [255, 157, 167], [186, 176, 172]]


def _reward_tab(name, show, hide):
    return rrb.Vertical(
        rrb.Spatial2DView(name=f"{name} reward", origin="/rewards", contents=["+ /rewards/**", f"- /rewards/{hide}/**"]),
        rrb.TimeSeriesView(name=f"{name} chart", origin=f"/{show}"),
        name=name, row_shares=[2, 3],
    )


def _blueprint(field):
    x, y = field["length"] / 2 + 0.3, field["width"] / 2 + 0.3
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(
                    name="Pitch", origin="/pitch", background=[27, 85, 58],
                    visual_bounds=rrb.VisualBounds2D(x_range=[-x, x], y_range=[-y, y]),
                ),
                rrb.TimeSeriesView(name="Learner turn (rad/s)", origin="/turn"),
                row_shares=[3, 1],
            ),
            rrb.Tabs(
                _reward_tab("Step", "reward", "cum"),
                _reward_tab("Cumulative", "reward_cum", "step"),
            ),
            column_shares=[3, 2],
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
        heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
        rec.log("pitch/learner", rr.Points2D(positions[learner], colors=[255, 255, 255], radii=0.135, draw_order=29))
        rec.log("pitch/robots", rr.Points2D(positions, colors=colors, radii=0.1, draw_order=30))
        rec.log("pitch/headings", rr.Arrows2D(
            origins=positions, vectors=0.3 * heading, colors=[255, 255, 255], radii=0.022, draw_order=31,
        ))
        # Tags sit behind the robot, away from its heading arrow; labels hang below their anchor.
        rec.log("pitch/tags", rr.Points2D(
            positions - 0.3 * heading - [0, 0.1], radii=0, colors=[240, 244, 240], labels=labels, show_labels=True, draw_order=32,
        ))
        rec.log("pitch/ball", rr.Points2D([ball[i]], colors=[255, 215, 72], radii=0.045, draw_order=40))
        rec.log(
            "pitch/trail", rr.LineStrips2D([ball[max(0, i - 7) : i + 1]], colors=[237, 199, 98], radii=0.012)
        )


def _turn(rec, trace, t):
    """One timeline: requested and applied turn rate, kick-controller steps on the applied line,
    kick requests along the top and ball contact along the bottom."""
    if not trace or not trace["turn_requested"]:
        return
    t = np.asarray(t)
    requested, applied = np.asarray(trace["turn_requested"]), np.asarray(trace["turn_applied"])
    top = max(np.abs(requested).max(), np.abs(applied).max(), 0.5) * 1.15
    rec.log("turn/requested", rr.SeriesLines(colors=SERIES[0], widths=1.5, names="requested"), static=True)
    rec.log("turn/applied", rr.SeriesLines(colors=SERIES[1], widths=1.5, names="applied"), static=True)
    for name, values in (("requested", requested), ("applied", applied)):
        rec.send_columns(f"turn/{name}", indexes=[rr.TimeColumn("t", duration=t)], columns=rr.Scalars.columns(scalars=values))
    marks = (
        ("kick_control", "kick controller", applied, SERIES[2], "circle"),
        ("kick_request", "kick request", np.full(len(t), top), SERIES[3], "down"),
        ("strike", "strike", np.full(len(t), -top), SERIES[4], "diamond"),
        ("touch", "touch (owns ball)", np.full(len(t), -top), SERIES[5], "up"),
    )
    for key, label, y, color, marker in marks:
        hit = np.asarray(trace[key]) > 0
        rec.log(f"turn/{key}", rr.SeriesPoints(colors=color, names=label, markers=marker, marker_sizes=3), static=True)
        if hit.any():
            rec.send_columns(f"turn/{key}", indexes=[rr.TimeColumn("t", duration=t[hit])], columns=rr.Scalars.columns(scalars=y[hit]))


def _strips(rec, path, times, start, end, radius, values):
    """One strip per frame from start to end, coloured by the sign of values."""
    rec.log(path, rr.LineStrips2D.from_fields(radii=radius, draw_order=2), static=True)
    rec.send_columns(path, indexes=times, columns=rr.LineStrips2D.columns(
        strips=np.stack((start, end), axis=1), colors=_signed(values),
    ))


def _signed(values):
    return np.where(values[:, None] < 0, NEG, np.where(values[:, None] > 0, POS, MUTED)).astype(np.uint8)


def _symlog(values, peak):
    # Spans three decades below the peak, so tiny and huge steps both move the needle.
    eps = (peak or 1) / 1000
    return np.sign(values) * np.log1p(np.abs(values) / eps) / np.log1p((peak or 1) / eps)


def _rewards(rec, frames, weights):
    """Per term one row: name, value and gauge; a step and a cumulative copy share the names."""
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

    ys = ROW * np.arange(1, len(rows) + 1) + ROW // 2 * (np.arange(len(rows)) == len(rows) - 1)
    mid = ys + 8  # Labels hang below their anchor; gauges align with the label middle.
    rule = ys[-1] - 4  # Between the last term and TOTAL.
    # Invisible corners pin the fitted bounds around the labels.
    rec.log("rewards/frame", rr.LineStrips2D([[[0, -4], [GAUGE_X + HALF + 8, ys[-1] + 18]]], radii=0), static=True)
    rec.log("rewards/names", rr.Points2D(
        [[NAME_X, 0]] + [[NAME_X, y] for y in ys], radii=0, colors=[MUTED] + [TEXT] * len(rows),
        labels=["term ×weight"] + [row[0] for row in rows], show_labels=True,
    ), static=True)
    rec.log("rewards/rule", rr.LineStrips2D([[[4, rule], [GAUGE_X + HALF + 4, rule]]], colors=RULE, radii=0.6), static=True)
    axis = [[[GAUGE_X - HALF, y], [GAUGE_X + HALF, y]] for y in mid] + [[[GAUGE_X, y - 6], [GAUGE_X, y + 6]] for y in mid]
    for tab, title, scale in (("step", "step", "−   log   +"), ("cum", "cumulative", "−  linear  +")):
        rec.log(f"rewards/{tab}/head", rr.Points2D(
            [[VALUE_X, 0], [GAUGE_X, 0]], radii=0, colors=MUTED, labels=[title, scale], show_labels=True,
        ), static=True)
        rec.log(f"rewards/{tab}/axis", rr.LineStrips2D(axis, colors=RULE, radii=0.8, draw_order=0), static=True)
    for (_, path, step, running), y, m in zip(rows, ys, mid, strict=True):
        rec.send_columns(f"reward/{path}", indexes=times, columns=rr.Scalars.columns(scalars=step))
        rec.send_columns(f"reward_cum/{path}", indexes=times, columns=rr.Scalars.columns(scalars=running))
        for tab, values in (("step", step), ("cum", running)):
            rec.log(f"rewards/{tab}/{path}/value", rr.Points2D([[VALUE_X, y]], radii=0, show_labels=True), static=True)
            rec.send_columns(f"rewards/{tab}/{path}/value", indexes=times, columns=rr.Points2D.columns(
                labels=[f"{v:+.3f}" if v else "0.000" for v in values], colors=_signed(values),
            ))
        n = len(step)
        centre = np.tile([GAUGE_X, m], (n, 1))
        swing = np.column_stack((GAUGE_X + HALF * _symlog(step, step_peak), np.full(n, m)))
        _strips(rec, f"rewards/step/{path}/arm", times, centre, swing, 1.0, step)
        _strips(rec, f"rewards/step/{path}/needle", times, swing - [0, 6], swing + [0, 6], 2.0, step)
        bar = np.column_stack((GAUGE_X + HALF * running / cum_peak, np.full(n, m)))
        _strips(rec, f"rewards/cum/{path}/bar", times, centre, bar, 4, running)
    terms = sorted(name for name in frames["reward"])  # Sorted by name: colours stable across episodes.
    for root in ("reward", "reward_cum"):
        for i, name in enumerate(terms):
            path = "terms/total" if name == "total" else rr.escape_entity_path_part(name)
            rec.log(f"{root}/{path}", rr.SeriesLines(colors=SERIES[i % len(SERIES)], names=name), static=True)
        rec.log(f"{root}/total", rr.SeriesLines(colors=TEXT, widths=2.5, names="total"), static=True)


def _record(ep, run, path, blueprint):
    rec = rr.RecordingStream("soccer_eval")
    rec.save(path, default_blueprint=blueprint)
    try:
        name = f"{run}/{ep['checkpoint']}/{ep['scenario']}/ep{ep['episode']}"
        rec.send_recording_name(name)
        _pitch(rec, ep["field"])
        _play(rec, ep["frames"], ep["robots"])
        _rewards(rec, ep["frames"], ep["reward_weights"])
        _turn(rec, ep["frames"].get("trace"), ep["frames"]["t"])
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
    # Several evaluations merge into their common folder, never into one evaluation's own replay.
    folder = Path(os.path.commonpath([d.resolve() for d in eval_dirs])) if len(eval_dirs) > 1 else eval_dirs[0]
    out = folder / "replay.rrd"
    replay = build(eval_dirs, out)
    host = os.environ.get("SOCCER_EVAL_HOST") or tailscale_name() or socket.gethostname()
    serve(replay, host)
