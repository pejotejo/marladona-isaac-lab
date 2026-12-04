"""Evaluation episodes as Rerun recordings, served from one Rerun data server.

Each evaluation is one dataset and each of its episodes one segment, stored as one file in
`<eval dir>/replay/` next to the episode JSON. Clicking an evaluation in the viewer's Sources
panel lists all of its episodes below it and opens the first (see serve.py).
"""

import os
import re
import signal
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from threading import Event, Thread

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from .record import read_episode
from .serve import child, free_port, serve, tailscale_name

# Bump when the recording layout changes: replays of an older format are rebuilt.
FORMAT = "5"
REPLAY = "replay"
LAYOUT = "layout.rbl"  # Blueprint of the evaluation, beside its episode files.
TIMELINE = "time"
RESCAN_S = 20

TEAM_COLORS = {"own": [70, 150, 255], "opp": [255, 110, 90]}
# Mid tones: Rerun draws labels on theme-coloured chips, so text must read on light and dark alike.
TEXT, MUTED, RULE = [118, 128, 136], [128, 136, 142], [128, 136, 142]
POS, NEG = [40, 170, 110], [232, 92, 70]  # Reward sign, in the reward panel.
# Reward panel layout in panel units; Rerun fits the view to the content.
NAME_X, VALUE_X, GAUGE_X, HALF, ROW = 50, 140, 255, 75, 16
KICK = [255, 150, 30]
BALL = [255, 215, 72]
# Chart line per reward term (Tableau 10 without red/green); stable across episodes.
SERIES = [[78, 121, 167], [242, 142, 43], [176, 122, 161], [118, 183, 178], [237, 201, 72],
          [156, 117, 95], [255, 157, 167], [186, 176, 172]]
# Pitch overlays, toggled with the eye icons under Pitch > overlays in the Blueprint panel: (name, shown at start).
OVERLAYS = (("kick_target", True), ("ball_path", True), ("walk_path", False), ("control", False))
CONTROL_CELL = 0.05  # Metres per pixel of the closest-robot map.
# The two reward tabs: entity root and tab name.
REWARD_TABS = (("step", "Step"), ("cumulative", "Cumulative"))


def _blueprint(field):
    x, y = field["length"] / 2 + 0.3, field["width"] / 2 + 0.3
    so_far = rrb.VisibleTimeRanges([rrb.VisibleTimeRange(
        TIMELINE, start=rr.TimeRangeBoundary.infinite(), end=rr.TimeRangeBoundary.cursor_relative())])
    overrides = {}
    for name, shown in OVERLAYS:
        settings = [] if shown else [rrb.EntityBehavior(visible=False)]
        if name.endswith("_path"):
            settings.append(so_far)  # Everything from the episode start up to the time cursor.
        if settings:
            overrides[f"/overlays/{name}"] = settings
    # Each tab: the reward table of its kind (the shared names plus its own values and gauges), then its lines.
    tabs = [rrb.Vertical(
        rrb.Spatial2DView(name=f"{name} reward", origin="/rewards",
                          contents=["+ /rewards/**"] + [f"- /rewards/{other}/**" for other, _ in REWARD_TABS if other != root]),
        rrb.TimeSeriesView(name=f"{name} over time", origin=f"/lines/{root}"),
        name=name, row_shares=[2, 3]) for root, name in REWARD_TABS]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(  # Overlays sit at the top of its entity tree, one eye icon each.
                    name="Pitch", origin="/", contents=["+ /pitch/**", "+ /overlays/**"], background=[27, 85, 58],
                    overrides=overrides,
                    visual_bounds=rrb.VisualBounds2D(x_range=[-x, x], y_range=[-y, y]),
                ),
                rrb.TimeSeriesView(name="Learner turn (rad/s)", origin="/turn"),
                row_shares=[3, 1],
            ),
            rrb.Tabs(*tabs, name="Rewards"),
            column_shares=[3, 2],
        ),
        rrb.BlueprintPanel(state="expanded"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=TIMELINE),
    )


def _pitch(rec, field):
    x, y = field["length"] / 2, field["width"] / 2
    g = field["goal_width"] / 2
    lines = [[[-x, -y], [x, -y], [x, y], [-x, y], [-x, -y]], [[0, -y], [0, y]]]
    rec.log("pitch/field", rr.LineStrips2D(lines, colors=[220, 230, 220], radii=0.012), static=True)
    for team, side in (("own", -1), ("opp", 1)):
        goal = [[side * x, -g], [side * (x + 0.12), -g], [side * (x + 0.12), g], [side * x, g]]
        rec.log(f"pitch/goals/{team}", rr.LineStrips2D([goal], colors=TEAM_COLORS[team], radii=0.02), static=True)


def _control_grid(field):
    """Cell centres of the closest-robot map, which covers the pitch: (rows, columns, xy), row 0 at -y."""
    half = np.array([field["length"], field["width"]]) / 2
    columns, rows = (int(n) for n in np.ceil(2 * half / CONTROL_CELL))
    xs = -half[0] + (np.arange(columns) + 0.5) * CONTROL_CELL
    ys = -half[1] + (np.arange(rows) + 0.5) * CONTROL_CELL
    return np.stack(np.meshgrid(xs, ys), axis=-1)


def _closest(grid, positions, field, margin=0.3):
    """Per frame and cell, 1 + the index of the closest robot on or near the pitch (0: none there).
    `positions` is (frames, robots, xy); parked robots stand outside the margin."""
    half = np.array([field["length"], field["width"]]) / 2 + margin
    playing = (np.abs(positions) <= half).all(-1)  # (frames, robots)
    cells = grid.reshape(-1, 1, 2)
    out = np.zeros((len(positions), *grid.shape[:2]), dtype=np.uint8)
    for f, xy in enumerate(positions):
        if playing[f].any():
            distance = ((cells - xy[None]) ** 2).sum(-1)
            distance[:, ~playing[f]] = np.inf
            out[f] = 1 + distance.argmin(1).reshape(grid.shape[:2])
    return out


def _shade(colour, k, n):
    """The k-th of n shades of a team colour, from lighter to darker, so teammates' areas differ."""
    factor = 1.0 if n == 1 else 1.25 - 0.5 * k / (n - 1)
    return [int(min(255, c * factor)) for c in colour]


def _signed(values):
    """Green for positive, red for negative, grey for zero: one colour per value."""
    return np.where(values[:, None] < 0, NEG, np.where(values[:, None] > 0, POS, MUTED)).astype(np.uint8)


def _symlog(values, peak):
    """Signed log scale in [-1, 1] spanning three decades below the peak, so tiny and huge steps both move."""
    eps = (peak or 1) / 1000
    return np.sign(values) * np.log1p(np.abs(values) / eps) / np.log1p((peak or 1) / eps)


class _Episode:
    """Writes one episode as one recording on the `time` timeline."""

    def __init__(self, rec, ep):
        self.rec, self.frames = rec, ep["frames"]
        self.t = np.asarray(self.frames["t"], dtype=float)
        self.robots, self.field = ep["robots"], ep["field"]

    def send(self, path, columns, at=None):
        """Rows at the given times (default: one per frame)."""
        times = self.t if at is None else np.asarray(at, dtype=float)
        self.rec.send_columns(path, indexes=[rr.TimeColumn(TIMELINE, duration=times)], columns=columns)

    def play(self):
        """Robots, headings, tags, ball and the short ball trail."""
        ball = np.asarray(self.frames["ball"], dtype=np.float32)
        poses = np.asarray(self.frames["robots"], dtype=np.float32)  # (frames, robots, x/y/yaw)
        steps, count = poses.shape[:2]
        positions = poses[..., :2]
        heading = np.stack((np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)
        learner = np.array([r["control"] == "learner" for r in self.robots])
        rec = self.rec

        def points(path, xy):
            self.send(path, rr.Points2D.columns(positions=xy.reshape(-1, 2)).partition([xy.shape[1]] * steps))

        rec.log("pitch/learner", rr.Points2D.from_fields(colors=[255, 255, 255], radii=0.135, draw_order=29), static=True)
        points("pitch/learner", positions[:, learner])
        rec.log("pitch/robots", rr.Points2D.from_fields(radii=0.1, colors=self.team_colors(), draw_order=30), static=True)
        points("pitch/robots", positions)
        # Tags sit behind the robot, away from its heading arrow; labels hang below their anchor.
        rec.log("pitch/tags", rr.Points2D.from_fields(radii=0, colors=[240, 244, 240], labels=self.labels(),
                                                     show_labels=True, draw_order=32), static=True)
        points("pitch/tags", positions - 0.3 * heading - [0, 0.1])
        rec.log("pitch/ball", rr.Points2D.from_fields(colors=BALL, radii=0.045, draw_order=40), static=True)
        points("pitch/ball", ball[:, None])
        rec.log("pitch/headings", rr.Arrows2D.from_fields(colors=[255, 255, 255], radii=0.022, draw_order=31), static=True)
        self.send("pitch/headings", rr.Arrows2D.columns(
            origins=positions.reshape(-1, 2), vectors=0.3 * heading.reshape(-1, 2)).partition([count] * steps))
        rec.log("pitch/trail", rr.LineStrips2D.from_fields(colors=[237, 199, 98], radii=0.012), static=True)
        self.send("pitch/trail", rr.LineStrips2D.columns(strips=[ball[max(0, i - 7) : i + 1] for i in range(steps)]))
        self.overlays(ball, positions)

    def labels(self):
        """L = learner, T = teammate, O = opponent."""
        return ["L" if r["control"] == "learner" else f"{'T' if r['team'] == 'own' else 'O'}{r['index']}"
                for r in self.robots]

    def team_colors(self, alpha=255):
        return [[*TEAM_COLORS[r["team"]], alpha] for r in self.robots]

    def overlays(self, ball, positions):
        """Kick target, ball and walk paths so far, and which robot is closest to each point."""
        rec, steps, count = self.rec, len(self.t), positions.shape[1]
        kicks = [e for e in self.frames["events"] if e["type"] == "kick_target"]
        rec.log("overlays/kick_target", rr.Arrows2D.from_fields(colors=KICK, radii=0.025, draw_order=45), static=True)
        rec.log("overlays/kick_target/mark", rr.Points2D.from_fields(colors=KICK, radii=0.07, draw_order=44),
                static=True)
        # An empty row at the start, so the overlay is listed even in an episode without kicks.
        empty = np.zeros((0, 2), dtype=np.float32)
        self.send("overlays/kick_target", rr.Arrows2D.columns(origins=empty, vectors=empty).partition([0]),
                  at=self.t[:1])
        if kicks:
            origin = np.array([k["origin"] for k in kicks], dtype=np.float32)
            target = np.array([k["target"] for k in kicks], dtype=np.float32)
            at = [k["t"] for k in kicks]
            self.send("overlays/kick_target", rr.Arrows2D.columns(origins=origin, vectors=target - origin), at=at)
            self.send("overlays/kick_target/mark", rr.Points2D.columns(positions=target), at=at)
        # Each frame adds the segment walked since the previous frame; the view shows all rows so far.
        previous = np.concatenate((ball[:1], ball[:-1]))
        rec.log("overlays/ball_path", rr.LineStrips2D.from_fields(colors=[*BALL, 200], radii=0.015, draw_order=26),
                static=True)
        self.send("overlays/ball_path", rr.LineStrips2D.columns(strips=np.stack((previous, ball), axis=1)))
        before = np.concatenate((positions[:1], positions[:-1]))
        segments = np.stack((before, positions), axis=2).reshape(-1, 2, 2)  # (frames * robots, 2 points, xy)
        rec.log("overlays/walk_path", rr.LineStrips2D.from_fields(radii=0.02, colors=self.team_colors(170),
                                                                  draw_order=25), static=True)
        self.send("overlays/walk_path", rr.LineStrips2D.columns(strips=segments).partition([count] * steps))
        self.control(positions)

    def control(self, positions):
        """Each pitch cell in the colour of the robot closest to it: a shade of its team's colour."""
        path, grid = "overlays/control", _control_grid(self.field)
        teams = [r["team"] for r in self.robots]
        infos = [rr.AnnotationInfo(id=0, color=[0, 0, 0, 0])]
        for i, (robot, label) in enumerate(zip(self.robots, self.labels(), strict=True)):
            mates = [j for j, team in enumerate(teams) if team == robot["team"]]
            colour = _shade(TEAM_COLORS[robot["team"]], mates.index(i), len(mates))
            infos.append(rr.AnnotationInfo(id=i + 1, label=f"closest: {label}", color=colour))
        self.rec.log(path, rr.AnnotationContext(infos), static=True)
        # Pixel (column, row) covers the cell whose lower corner is at the pitch corner + (column, row) * cell.
        corner = -np.array([self.field["length"], self.field["width"]]) / 2
        self.rec.log(path, rr.Transform3D(translation=[*corner, 0], scale=[CONTROL_CELL, CONTROL_CELL, 1]),
                     static=True)
        self.rec.log(path, rr.SegmentationImage.from_fields(opacity=0.45, draw_order=5), static=True)
        owner = _closest(grid, positions, self.field)
        image_format = rr.datatypes.ImageFormat(width=grid.shape[1], height=grid.shape[0], channel_datatype="U8")
        self.send(path, rr.SegmentationImage.columns(buffer=[o.tobytes() for o in owner],
                                                     format=[image_format] * len(owner)))

    def strips(self, path, start, end, radius, values):
        """One line per frame from start to end, coloured by the sign of values."""
        self.rec.log(path, rr.LineStrips2D.from_fields(radii=radius, draw_order=2), static=True)
        self.send(path, rr.LineStrips2D.columns(strips=np.stack((start, end), axis=1), colors=_signed(values)))

    def rewards(self, weights):
        """The reward panel: per term a row with its name ×weight, its value and a gauge, largest episode
        total first, TOTAL last. The Step tab's gauge is a needle on a log scale, the Cumulative tab's a bar;
        both scales are shared by all rows. The same values are lines over time below."""
        terms = sorted(self.frames["reward"])  # Sorted by name: line colours stable across episodes.
        values = {name: np.asarray(self.frames["reward"][name], dtype=float) for name in terms}
        total = np.sum(list(values.values()), axis=0) if terms else np.zeros(len(self.t))
        order = sorted(terms, key=lambda name: -abs(values[name].sum()))
        rows = [(f"{name} ×{weights[name]:g}", f"terms/{rr.escape_entity_path_part(name)}", values[name], np.cumsum(values[name]),
                 SERIES[terms.index(name) % len(SERIES)]) for name in order]
        rows.append(("TOTAL", "total", total, np.cumsum(total), TEXT))
        step_peak = max(float(np.abs(row[2]).max()) for row in rows)
        cum_peak = max(float(np.abs(row[3]).max()) for row in rows) or 1

        rec, n = self.rec, len(self.t)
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
        for tab, title, scale in (("step", "step", "−   log   +"), ("cumulative", "cumulative", "−  linear  +")):
            rec.log(f"rewards/{tab}/head", rr.Points2D(
                [[VALUE_X, 0], [GAUGE_X, 0]], radii=0, colors=MUTED, labels=[title, scale], show_labels=True,
            ), static=True)
            rec.log(f"rewards/{tab}/axis", rr.LineStrips2D(axis, colors=RULE, radii=0.8, draw_order=0), static=True)
        for (label, path, step, running, colour), y, m in zip(rows, ys, mid, strict=True):
            for tab, shown in (("step", step), ("cumulative", running)):
                rec.log(f"rewards/{tab}/{path}/value", rr.Points2D([[VALUE_X, y]], radii=0, show_labels=True), static=True)
                self.send(f"rewards/{tab}/{path}/value", rr.Points2D.columns(
                    labels=[f"{v:+.3f}" if v else "0.000" for v in shown], colors=_signed(shown)))
                rec.log(f"lines/{tab}/{path}", rr.SeriesLines(colors=colour, names=label, widths=2.5 if path == "total" else 1.5),
                        static=True)
                self.send(f"lines/{tab}/{path}", rr.Scalars.columns(scalars=shown))
            centre = np.tile([GAUGE_X, m], (n, 1))
            swing = np.column_stack((GAUGE_X + HALF * _symlog(step, step_peak), np.full(n, m)))
            self.strips(f"rewards/step/{path}/arm", centre, swing, 1.0, step)
            self.strips(f"rewards/step/{path}/needle", swing - [0, 6], swing + [0, 6], 2.0, step)
            bar = np.column_stack((GAUGE_X + HALF * running / cum_peak, np.full(n, m)))
            self.strips(f"rewards/cumulative/{path}/bar", centre, bar, 4, running)

    def turn(self):
        """Requested and applied turn rate, kick-controller steps on the applied line,
        kick requests along the top and ball contact along the bottom."""
        trace = self.frames.get("trace")
        if not trace or not trace["turn_requested"]:
            return
        rec = self.rec
        requested, applied = np.asarray(trace["turn_requested"]), np.asarray(trace["turn_applied"])
        top = max(np.abs(requested).max(), np.abs(applied).max(), 0.5) * 1.15
        rec.log("turn/requested", rr.SeriesLines(colors=SERIES[0], widths=1.5, names="requested"), static=True)
        rec.log("turn/applied", rr.SeriesLines(colors=SERIES[1], widths=1.5, names="applied"), static=True)
        for name, values in (("requested", requested), ("applied", applied)):
            self.send(f"turn/{name}", rr.Scalars.columns(scalars=values))
        marks = (
            ("kick_control", "kick controller", applied, SERIES[2], "circle"),
            ("kick_request", "kick request", np.full(len(self.t), top), SERIES[3], "down"),
            ("strike", "strike", np.full(len(self.t), -top), SERIES[4], "diamond"),
            ("touch", "touch (owns ball)", np.full(len(self.t), -top), SERIES[5], "up"),
        )
        for key, label, y, color, marker in marks:
            hit = np.asarray(trace[key]) > 0
            rec.log(f"turn/{key}", rr.SeriesPoints(colors=color, names=label, markers=marker, marker_sizes=3), static=True)
            if hit.any():
                self.send(f"turn/{key}", rr.Scalars.columns(scalars=y[hit]), at=self.t[hit])


def _name(text):
    """Rerun allows only [A-Za-z0-9 _.:-] in dataset names."""
    return re.sub(r"[^A-Za-z0-9 _.:-]", "_", text)


def dataset_name(eval_dir: Path) -> str:
    """`<policy> : <run> : <evaluation>` for <policy>/<run>/eval/<evaluation>, else `<parent> : <evaluation>`.
    Sources lists datasets sorted by name and cannot nest them, so these names group like folders."""
    eval_dir = Path(eval_dir)
    parent = eval_dir.parent
    run = f"{parent.parent.parent.name} : {parent.parent.name}" if parent.name == "eval" else parent.name
    return _name(f"{run} : {eval_dir.name}")


def episode_name(source: Path) -> str:
    """Episode `<scenario>/<k>.json` -> `<scenario> ep<kk>`: its name in the Sources panel."""
    return f"{source.parent.name} ep{int(source.stem):02d}"


def segment_id(source: Path) -> str:
    """Unique among all evaluations (runs may reuse evaluation names), since the viewer finds
    recordings by this id alone."""
    return _name(f"{episode_name(source)} : {dataset_name(source.parents[2])}")


def write_episode_recording(ep, path, segment, name):
    """One episode as one recording, which the data server serves as one segment."""
    rec = rr.RecordingStream(ep["policy"], recording_id=segment)
    rec.save(path)
    try:
        rec.send_recording_name(name)
        _pitch(rec, ep["field"])
        episode = _Episode(rec, ep)
        episode.play()
        episode.rewards(ep["reward_weights"])
        episode.turn()
        # Columns of the evaluation's table in the viewer.
        rewards = sum(np.sum(v) for v in ep["frames"]["reward"].values())
        metrics = {k: v for k, v in ep["metrics"].items() if k in ("goals_for", "goals_against") and v is not None}
        rec.send_property("episode", rr.AnyValues(end=ep["end_reason"], reward=round(float(rewards), 3), **metrics))
    finally:
        rec.disconnect()


def _convert(source, target):
    """Episode JSON to recording; returns the field for the layout."""
    ep = read_episode(source)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")  # Evaluation and a running viewer may both build it.
    write_episode_recording(ep, tmp, segment_id(source), episode_name(source))
    tmp.replace(target)
    return ep["field"]


def episodes(eval_dir: Path) -> list[Path]:
    return sorted(Path(eval_dir).glob("episodes/*/*.json"))


def recording_path(source: Path) -> Path:
    return source.parents[2] / REPLAY / f"{source.parent.name}_ep{source.stem}.rrd"


def prepare(eval_dir: Path, workers: int | None = None) -> Path:
    """Write the missing or outdated episode recordings and the layout into `<eval dir>/replay/`."""
    eval_dir = Path(eval_dir)
    out = eval_dir / REPLAY
    out.mkdir(exist_ok=True)
    (eval_dir.parent / LAYOUT).unlink(missing_ok=True)  # Per-run layout of format 3.
    stamp = out / "format"
    if not stamp.exists() or stamp.read_text().strip() != FORMAT:
        for old in [*out.glob("*.rrd"), *out.glob("*.rbl")]:
            old.unlink()
    sources = episodes(eval_dir)
    todo = [(s, recording_path(s)) for s in sources
            if not recording_path(s).exists() or recording_path(s).stat().st_mtime < s.stat().st_mtime]
    if len(todo) > 1:
        with ProcessPoolExecutor(min(workers or os.cpu_count() or 1, len(todo)), mp_context=get_context("spawn")) as pool:
            list(pool.map(_convert, *zip(*todo)))  # Waits for all of them.
    elif todo:
        _convert(*todo[0])
    if sources and not (out / LAYOUT).exists():
        _blueprint(read_episode(sources[0])["field"]).save("soccer_eval", out / LAYOUT)
    stamp.write_text(FORMAT + "\n")
    return out


def find_evals(roots: list[Path]) -> list[Path]:
    """Evaluation directories (those with episodes/*/*.json) at or below each root."""
    found = set()
    for root in roots:
        candidates = [root] if (root / "episodes").is_dir() else [p.parent for p in root.rglob("episodes") if p.is_dir()]
        found.update(d.resolve() for d in candidates if any(d.glob("episodes/*/*.json")))
    return sorted(found)


def expand(dirs: list[Path]) -> list[Path]:
    """Evaluations below the given directories; error if there are none."""
    result = find_evals(dirs)
    if not result:
        raise ValueError(f"No evaluations found in {', '.join(map(str, dirs))}. Run `subpolicies eval` first.")
    return result


class Catalog:
    """Keeps a Rerun data server in step with the evaluations below `roots`:
    one dataset per evaluation, one segment per episode."""

    def __init__(self, url, roots):
        from rerun import catalog

        self.catalog, self.roots = catalog, roots
        self.client = _connect(catalog, url)
        self.datasets, self.registered = {}, {}
        self.segments = {}  # Dataset id (lower-case hex) -> its segment ids in episode order.

    def sync(self):
        # Newest evaluations first: the server loads every file it registers, about 2 s per 120 episodes.
        for eval_dir in sorted(find_evals(self.roots), key=lambda d: (d / "episodes").stat().st_mtime, reverse=True):
            prepare(eval_dir)
            recordings = {recording_path(s): segment_id(s) for s in episodes(eval_dir)}
            mtimes = {p: p.stat().st_mtime for p in recordings}
            changed = [p for p, mtime in mtimes.items() if self.registered.get(p) != mtime]
            if not changed:
                continue
            dataset = self.dataset(eval_dir)
            dataset.register([p.resolve().as_uri() for p in changed],
                             on_duplicate=self.catalog.OnDuplicateSegmentLayer.REPLACE).wait()
            self.registered.update({p: mtimes[p] for p in changed})
            self.segments[str(dataset.id).lower()] = list(recordings.values())
            print(f"{dataset.name}: {len(recordings)} episodes", flush=True)

    def dataset(self, eval_dir):
        if eval_dir not in self.datasets:
            dataset = self.client.create_dataset(dataset_name(eval_dir))
            dataset.register_blueprint((eval_dir / REPLAY / LAYOUT).resolve().as_uri())
            self.datasets[eval_dir] = dataset
        return self.datasets[eval_dir]


def _connect(catalog, url, timeout_s=30):
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return catalog.CatalogClient(url)
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)


def show(roots: list[Path]):
    """Serve all evaluations below `roots` in Rerun's web viewer; new evaluations appear while it runs."""
    expand(roots)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # Stop the servers on SIGTERM too.
    data = free_port(9876)
    env = {**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "warn")}
    stop = Event()
    with child([sys.executable, "-m", "rerun", "server", "--port", str(data)], env=env):
        catalog = Catalog(f"rerun+http://127.0.0.1:{data}", roots)

        def scan():  # Registers in the background, so the address is up at once.
            while True:
                try:
                    catalog.sync()
                except (OSError, ValueError, RuntimeError) as error:  # Say a half-written evaluation; next scan retries.
                    print(f"Scan failed: {error}", flush=True)
                if stop.wait(RESCAN_S):
                    return

        Thread(target=scan, daemon=True).start()
        host = os.environ.get("SOCCER_EVAL_HOST") or tailscale_name() or socket.gethostname()
        try:
            serve(host, data, lambda dataset: catalog.segments.get(dataset.lower(), []))
        finally:
            stop.set()
