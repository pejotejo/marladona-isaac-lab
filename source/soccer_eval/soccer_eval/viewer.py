"""Evaluation episodes as Rerun recordings, served from one Rerun data server.

Each training run is one dataset and each of its evaluations one segment: opening the evaluation
loads all of its episodes. Every episode is a layer of that segment with its own timeline
(`<scenario> ep<k>`), so the timeline menu under the views switches episodes. The layers live in
`<eval dir>/replay/`, one file per episode, next to the episode JSON.
"""

import json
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
FORMAT = "3"
REPLAY = "replay"
INFO = "info"  # Layer with the pitch and the evaluation summary shown in the dataset table.
LAYOUT = "layout.rbl"  # Blueprint per run, beside its evaluations.
RESCAN_S = 20

TEAM_COLORS = {"own": [70, 150, 255], "opp": [255, 110, 90]}
TOTAL = [128, 136, 142]
KICK = [255, 150, 30]
BALL = [255, 215, 72]
# Chart line and bar per term (Tableau 10 without red/green); stable across episodes.
SERIES = [[78, 121, 167], [242, 142, 43], [176, 122, 161], [118, 183, 178], [237, 201, 72],
          [156, 117, 95], [255, 157, 167], [186, 176, 172]]
# Pitch overlays, toggled with the eye icons under Pitch > overlays in the Blueprint panel: (name, shown at start).
OVERLAYS = (("kick_target", True), ("ball_path", True), ("walk_path", False),
            ("heat_own", False), ("heat_opp", False))
HEAT_CELL = 0.1  # Metres per heatmap pixel.


def episode_timeline(scenario, episode):
    return f"{scenario} ep{int(episode):02d}"


def _blueprint(field, timelines):
    x, y = field["length"] / 2 + 0.3, field["width"] / 2 + 0.3
    so_far = rrb.VisibleTimeRanges([
        rrb.VisibleTimeRange(name, start=rr.TimeRangeBoundary.infinite(), end=rr.TimeRangeBoundary.cursor_relative())
        for name in timelines
    ])
    overrides = {}
    for name, shown in OVERLAYS:
        settings = [] if shown else [rrb.EntityBehavior(visible=False)]
        if name.endswith("_path"):
            settings.append(so_far)  # Everything from the episode start up to the time cursor.
        if settings:
            overrides[f"/overlays/{name}"] = settings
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
            rrb.Vertical(
                rrb.TextDocumentView(name="Rewards", origin="/rewards"),
                rrb.Tabs(
                    rrb.TimeSeriesView(name="Cumulative", origin="/reward_cum"),
                    rrb.TimeSeriesView(name="Step", origin="/reward"),
                ),
                row_shares=[2, 3],
            ),
            column_shares=[3, 2],
        ),
        rrb.BlueprintPanel(state="expanded"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=timelines[0] if timelines else None),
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


def _heat_grid(field, margin=0.4):
    """Lower corner and (columns, rows) of the heatmap grid: the pitch plus a margin."""
    half = np.array([field["length"], field["width"]]) / 2 + margin
    return -half, tuple(int(n) for n in np.ceil(2 * half / HEAT_CELL))


def _heatmap(xy, corner, size, colour, sigma=2.0):
    """Time spent per cell, blurred, as an RGBA image whose opacity grows with the time spent."""
    cells = np.floor((xy - corner) / HEAT_CELL).astype(int)
    inside = (cells >= 0).all(1) & (cells < size).all(1)
    counts = np.zeros(size[::-1])
    np.add.at(counts, (cells[inside, 1], cells[inside, 0]), 1)
    offsets = np.arange(-3 * int(sigma), 3 * int(sigma) + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    for axis in (0, 1):
        counts = np.apply_along_axis(np.convolve, axis, counts, kernel, mode="same")
    density = counts / counts.max() if counts.max() > 0 else counts
    rgba = np.zeros((*size[::-1], 4), dtype=np.uint8)
    rgba[..., :3] = colour
    rgba[..., 3] = np.round(220 * density**0.6)
    return rgba


GAUGE_CELLS = 8  # Characters on each side of a gauge's centre line.


def _gauge(fraction):
    """A centred text gauge for `fraction` in [-1, 1], in half-character steps: right is positive."""
    full, half = divmod(round(min(abs(fraction), 1) * GAUGE_CELLS * 2), 2)
    if fraction >= 0:
        bar = " " * GAUGE_CELLS + "│" + ("█" * full + "▌" * half).ljust(GAUGE_CELLS)
    else:
        bar = ("▐" * half + "█" * full).rjust(GAUGE_CELLS) + "│" + " " * GAUGE_CELLS
    return f"`{bar}`"


def _symlog(values, peak):
    """Three decades below the peak, so small and large steps both move the gauge."""
    eps = (peak or 1) / 1000
    return np.sign(values) * np.log1p(np.abs(values) / eps) / np.log1p((peak or 1) / eps)


def _number(value):
    return f"{value:+.3f}" if round(value, 3) else "0"


def _reward_tables(rows):
    """Markdown per frame: each term's weighted step value (gauge on a log scale) and cumulative sum
    (linear gauge); both scales are shared by all rows of the episode, total included."""
    steps = np.array([step for _, step in rows])
    sums = np.cumsum(steps, axis=1)
    step_gauge = _symlog(steps, np.abs(steps).max())
    sum_gauge = sums / (np.abs(sums).max() or 1)
    head = "| Term | Step | − log + | Cumulative | − linear + |\n|:--|--:|:-:|--:|:-:|\n"
    return [head + "\n".join(
        f"| {label} | {_number(steps[r, i])} | {_gauge(step_gauge[r, i])} | {_number(sums[r, i])} | {_gauge(sum_gauge[r, i])} |"
        for r, (label, _) in enumerate(rows)) for i in range(steps.shape[1])]


class _Episode:
    """Writes one episode on its own timeline. All layers of an evaluation share the entity paths,
    so data that differs between episodes goes on the episode timeline, never in static rows."""

    def __init__(self, rec, ep):
        self.rec, self.frames = rec, ep["frames"]
        self.timeline = episode_timeline(ep["scenario"], ep["episode"])
        self.t = np.asarray(self.frames["t"], dtype=float)
        self.robots, self.field = ep["robots"], ep["field"]

    def send(self, path, columns, at=None):
        """Rows at the given times (default: one per frame). A row at the episode start alone
        holds for the whole episode, since the views query the latest row at the time cursor."""
        times = self.t if at is None else np.asarray(at, dtype=float)
        self.rec.send_columns(path, indexes=[rr.TimeColumn(self.timeline, duration=times)], columns=columns)

    def start(self, path, columns):
        self.send(path, columns, at=self.t[:1])

    def play(self):
        """Robots, headings, tags, ball and the short ball trail."""
        ball = np.asarray(self.frames["ball"], dtype=np.float32)
        poses = np.asarray(self.frames["robots"], dtype=np.float32)  # (frames, robots, x/y/yaw)
        steps, count = poses.shape[:2]
        positions = poses[..., :2]
        heading = np.stack((np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)
        learner = np.array([r["control"] == "learner" for r in self.robots])
        # L = learner, T = teammate, O = opponent.
        labels = ["L" if mine else f"{'T' if r['team'] == 'own' else 'O'}{r['index']}"
                  for r, mine in zip(self.robots, learner, strict=True)]
        rec = self.rec

        def points(path, xy):
            self.send(path, rr.Points2D.columns(positions=xy.reshape(-1, 2)).partition([xy.shape[1]] * steps))

        rec.log("pitch/learner", rr.Points2D.from_fields(colors=[255, 255, 255], radii=0.135, draw_order=29), static=True)
        points("pitch/learner", positions[:, learner])
        rec.log("pitch/robots", rr.Points2D.from_fields(radii=0.1, draw_order=30), static=True)
        self.start("pitch/robots", rr.Points2D.columns(colors=self.team_colors()).partition([count]))
        points("pitch/robots", positions)
        # Tags sit behind the robot, away from its heading arrow; labels hang below their anchor.
        rec.log("pitch/tags", rr.Points2D.from_fields(radii=0, colors=[240, 244, 240], show_labels=True, draw_order=32),
                static=True)
        self.start("pitch/tags", rr.Points2D.columns(labels=labels).partition([count]))
        points("pitch/tags", positions - 0.3 * heading - [0, 0.1])
        rec.log("pitch/ball", rr.Points2D.from_fields(colors=BALL, radii=0.045, draw_order=40), static=True)
        points("pitch/ball", ball[:, None])
        rec.log("pitch/headings", rr.Arrows2D.from_fields(colors=[255, 255, 255], radii=0.022, draw_order=31), static=True)
        self.send("pitch/headings", rr.Arrows2D.columns(
            origins=positions.reshape(-1, 2), vectors=0.3 * heading.reshape(-1, 2)).partition([count] * steps))
        rec.log("pitch/trail", rr.LineStrips2D.from_fields(colors=[237, 199, 98], radii=0.012), static=True)
        self.send("pitch/trail", rr.LineStrips2D.columns(strips=[ball[max(0, i - 7) : i + 1] for i in range(steps)]))
        self.overlays(ball, positions)

    def team_colors(self, alpha=255):
        return [[*TEAM_COLORS[r["team"]], alpha] for r in self.robots]

    def overlays(self, ball, positions):
        """Kick target, ball and walk paths so far, and where each team stood over the episode."""
        rec, steps, count = self.rec, len(self.t), positions.shape[1]
        kicks = [e for e in self.frames["events"] if e["type"] == "kick_target"]
        rec.log("overlays/kick_target", rr.Arrows2D.from_fields(colors=KICK, radii=0.025, draw_order=45), static=True)
        rec.log("overlays/kick_target/mark", rr.Points2D.from_fields(colors=KICK, radii=0.07, draw_order=44),
                static=True)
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
        rec.log("overlays/walk_path", rr.LineStrips2D.from_fields(radii=0.02, draw_order=25), static=True)
        self.start("overlays/walk_path", rr.LineStrips2D.columns(colors=self.team_colors(170)).partition([count]))
        self.send("overlays/walk_path", rr.LineStrips2D.columns(strips=segments).partition([count] * steps))
        corner, size = _heat_grid(self.field)
        for team in ("own", "opp"):
            path = f"overlays/heat_{team}"
            # Pixel (column, row) covers the cell at corner + (column, row) * HEAT_CELL.
            rec.log(path, rr.Transform3D(translation=[*corner, 0], scale=[HEAT_CELL, HEAT_CELL, 1]), static=True)
            rec.log(path, rr.Image.from_fields(draw_order=5, magnification_filter="Linear",
                                                 opacity=0.99), static=True)  # Below 1: rerun alpha-blends it.
            mine = np.array([r["team"] == team for r in self.robots])
            if mine.any():
                rgba = _heatmap(positions[:, mine].reshape(-1, 2), corner, size, TEAM_COLORS[team])
                self.start(path, rr.Image.columns(buffer=[rgba.tobytes()], format=[rr.datatypes.ImageFormat(
                    width=size[0], height=size[1], color_model="RGBA", channel_datatype="U8")]))

    def rewards(self, weights):
        """Reward table with a gauge per value, and the same values as chart lines."""
        terms = sorted(self.frames["reward"])  # Sorted by name: colours stable across episodes.
        values = {name: np.asarray(self.frames["reward"][name], dtype=float) for name in terms}
        total = np.sum(list(values.values()), axis=0) if terms else np.zeros(len(self.t))
        rows = [(f"{name} ×{weights[name]:g}", values[name]) for name in terms]
        rows.sort(key=lambda row: abs(row[1].sum()), reverse=True)  # Largest episode contribution first.
        rows.append(("**total**", total))
        self.rec.log("rewards", rr.TextDocument.from_fields(media_type=rr.MediaType.MARKDOWN), static=True)
        self.send("rewards", rr.TextDocument.columns(text=_reward_tables(rows)))
        for i, name in enumerate(terms):
            colour, path = SERIES[i % len(SERIES)], "terms/" + rr.escape_entity_path_part(name)
            self.lines(path, rr.SeriesLines(colors=colour, names=f"{name} ×{weights[name]:g}"), values[name])
        self.lines("total", rr.SeriesLines(colors=TOTAL, widths=2.5, names="total"), total)

    def lines(self, path, style, step):
        for root, series in (("reward", step), ("reward_cum", np.cumsum(step))):
            self.rec.log(f"{root}/{path}", style, static=True)
            self.send(f"{root}/{path}", rr.Scalars.columns(scalars=series))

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


def segment_id(eval_dir: Path) -> str:
    return _name(Path(eval_dir).name)


def dataset_name(eval_dir: Path) -> str:
    """`<policy> <run>` for <policy>/<run>/eval/<evaluation>, otherwise the parent folder's name."""
    parent = Path(eval_dir).parent
    if parent.name == "eval":
        return _name(f"{parent.parent.parent.name} {parent.parent.name}")
    return _name(parent.name)


def write_episode_layer(ep, path, segment):
    """One episode as one layer of the evaluation's segment (all layers share the recording id)."""
    rec = rr.RecordingStream(ep["policy"], recording_id=segment)
    rec.save(path)
    try:
        episode = _Episode(rec, ep)
        episode.play()
        episode.rewards(ep["reward_weights"])
        episode.turn()
    finally:
        rec.disconnect()


def write_info_layer(eval_dir, path, field):
    """Pitch lines and the evaluation summary, which appears as columns in the dataset table."""
    rec = rr.RecordingStream("soccer_eval", recording_id=segment_id(eval_dir))
    rec.save(path)
    try:
        rec.send_recording_name(Path(eval_dir).name)
        _pitch(rec, field)
        summary_path = Path(eval_dir) / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            episodes = sum(next(iter(metrics.values()))["n"] for metrics in summary.values())

            def mean(metric):  # Over all episodes of all scenarios.
                rows = [m[metric] for m in summary.values() if metric in m and m[metric]["n"]]
                return round(sum(r["mean"] * r["n"] for r in rows) / sum(r["n"] for r in rows), 3) if rows else None

            values = {k: v for k, v in (("goals_for", mean("goals_for")), ("goals_against", mean("goals_against")))
                      if v is not None}
            rec.send_property("summary", rr.AnyValues(episodes=episodes, **values))
    finally:
        rec.disconnect()


def _convert(source, target, segment):
    """Episode JSON to layer; returns the field for the layout."""
    ep = read_episode(source)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")  # Evaluation and a running viewer may both build it.
    write_episode_layer(ep, tmp, segment)
    tmp.replace(target)
    return ep["field"]


def episodes(eval_dir: Path) -> list[Path]:
    return sorted(Path(eval_dir).glob("episodes/*/*.json"))


def layer_name(source: Path) -> str:
    return f"{source.parent.name}_ep{source.stem}"


def prepare(eval_dir: Path, workers: int | None = None) -> Path:
    """Write the missing or outdated layers into `<eval dir>/replay/`: one per episode plus `info`."""
    eval_dir = Path(eval_dir)
    out = eval_dir / REPLAY
    out.mkdir(exist_ok=True)
    stamp = out / "format"
    if not stamp.exists() or stamp.read_text().strip() != FORMAT:
        for old in [*out.glob("*.rrd"), *out.glob("*.rbl")]:
            old.unlink()
    segment = segment_id(eval_dir)
    sources = episodes(eval_dir)
    todo = []
    for source in sources:
        target = out / f"{layer_name(source)}.rrd"
        if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
            todo.append((source, target, segment))
    if len(todo) > 1:
        with ProcessPoolExecutor(min(workers or os.cpu_count() or 1, len(todo)), mp_context=get_context("spawn")) as pool:
            list(pool.map(_convert, *zip(*todo)))  # Waits for all of them.
    elif todo:
        _convert(*todo[0])
    info = out / f"{INFO}.rrd"
    summary = eval_dir / "summary.json"
    newest = max([s.stat().st_mtime for s in sources[:1]] + ([summary.stat().st_mtime] if summary.exists() else []))
    if sources and (not info.exists() or info.stat().st_mtime < newest):
        tmp = info.with_suffix(f".{os.getpid()}.tmp")
        write_info_layer(eval_dir, tmp, read_episode(sources[0])["field"])
        tmp.replace(info)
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
    one dataset per run, one segment per evaluation, one layer per episode."""

    def __init__(self, url, roots):
        from rerun import catalog

        self.catalog, self.roots = catalog, roots
        self.client = _connect(catalog, url)
        self.datasets, self.timelines, self.registered = {}, {}, {}

    def sync(self):
        # Newest evaluations first: the server loads every file it registers, about 2 s per 120 episodes.
        for eval_dir in sorted(find_evals(self.roots), key=lambda d: (d / "episodes").stat().st_mtime, reverse=True):
            replay = prepare(eval_dir)
            layers = {p: p.stat().st_mtime for p in sorted(replay.glob("*.rrd"))}
            changed = [p for p, mtime in layers.items() if self.registered.get(p) != mtime]
            if not changed:
                continue
            dataset = self.dataset(eval_dir)
            dataset.register([p.resolve().as_uri() for p in changed], layer_name=[p.stem for p in changed],
                             on_duplicate=self.catalog.OnDuplicateSegmentLayer.REPLACE).wait()
            self.registered.update({p: layers[p] for p in changed})
            print(f"{dataset.name} / {segment_id(eval_dir)}: {len(layers) - 1} episodes", flush=True)

    def dataset(self, eval_dir):
        """The run's dataset, with a layout that knows every episode timeline registered so far."""
        key = eval_dir.parent
        if key not in self.datasets:
            self.datasets[key] = self.client.create_dataset(dataset_name(eval_dir))
            self.timelines[key] = set()
        sources = episodes(eval_dir)
        names = {episode_timeline(s.parent.name, s.stem) for s in sources}
        if not names <= self.timelines[key]:
            self.timelines[key] |= names
            layout = key / LAYOUT
            _blueprint(read_episode(sources[0])["field"], sorted(self.timelines[key])).save("soccer_eval", layout)
            self.datasets[key].register_blueprint(layout.resolve().as_uri())
        return self.datasets[key]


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
            serve(host, data)
        finally:
            stop.set()
