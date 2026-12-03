"""Evaluation episodes as Rerun recordings, served from one Rerun data server.

Each evaluation keeps one .rrd per episode in `<eval dir>/replay/`. `show` registers every
evaluation under the given roots as a dataset (one segment per episode), so the viewer's
Sources panel lists all trainings and loads only the episode you open.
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
FORMAT = "2"
REPLAY = "replay"
LAYOUT = "layout.rbl"
RESCAN_S = 20

TEAM_COLORS = {"own": [70, 150, 255], "opp": [255, 110, 90]}
TOTAL = [128, 136, 142]
# Chart line per term (Tableau 10 without red/green); same in both tabs.
SERIES = [[78, 121, 167], [242, 142, 43], [176, 122, 161], [118, 183, 178], [237, 201, 72],
          [156, 117, 95], [255, 157, 167], [186, 176, 172]]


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
    """Robots, headings, tags, ball and trail: static style, one column of positions per entity."""
    times = [rr.TimeColumn("t", duration=frames["t"])]
    ball = np.asarray(frames["ball"], dtype=np.float32)
    poses = np.asarray(frames["robots"], dtype=np.float32)  # (frames, robots, x/y/yaw)
    steps, count = poses.shape[:2]
    positions = poses[..., :2]
    heading = np.stack((np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)
    learner = np.array([r["control"] == "learner" for r in robots])
    # L = learner, T = teammate, O = opponent.
    labels = ["L" if mine else f"{'T' if r['team'] == 'own' else 'O'}{r['index']}" for r, mine in zip(robots, learner, strict=True)]

    def points(path, xy, **style):
        rec.log(path, rr.Points2D.from_fields(**style), static=True)
        rec.send_columns(path, indexes=times, columns=rr.Points2D.columns(
            positions=xy.reshape(-1, 2)).partition([xy.shape[1]] * steps))

    points("pitch/learner", positions[:, learner], colors=[255, 255, 255], radii=0.135, draw_order=29)
    points("pitch/robots", positions, colors=[TEAM_COLORS[r["team"]] for r in robots], radii=0.1, draw_order=30)
    # Tags sit behind the robot, away from its heading arrow; labels hang below their anchor.
    points("pitch/tags", positions - 0.3 * heading - [0, 0.1], radii=0, colors=[240, 244, 240], labels=labels,
           show_labels=True, draw_order=32)
    points("pitch/ball", ball[:, None], colors=[255, 215, 72], radii=0.045, draw_order=40)
    rec.log("pitch/headings", rr.Arrows2D.from_fields(colors=[255, 255, 255], radii=0.022, draw_order=31), static=True)
    rec.send_columns("pitch/headings", indexes=times, columns=rr.Arrows2D.columns(
        origins=positions.reshape(-1, 2), vectors=0.3 * heading.reshape(-1, 2)).partition([count] * steps))
    rec.log("pitch/trail", rr.LineStrips2D.from_fields(colors=[237, 199, 98], radii=0.012), static=True)
    rec.send_columns("pitch/trail", indexes=times, columns=rr.LineStrips2D.columns(
        strips=[ball[max(0, i - 7) : i + 1] for i in range(steps)]))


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


def _number(value):
    return f"{value:+.3f}" if round(value, 3) else "0"


def _table(terms, total, i):
    """Markdown reward table at frame i: weighted step and cumulative value per term, then the sum."""
    lines = ["| Term | Weight | Step | Cumulative |", "|:--|--:|--:|--:|"]
    for name, weight, step, running in terms:
        lines.append(f"| {name} | ×{weight:g} | {_number(step[i])} | {_number(running[i])} |")
    lines.append(f"| **Total** | | **{_number(total[0][i])}** | **{_number(total[1][i])}** |")
    return "\n".join(lines)


def _rewards(rec, frames, weights):
    """Reward table plus one line per term (and the total) in the Cumulative and Step charts."""
    times = [rr.TimeColumn("t", duration=frames["t"])]
    terms = [(name, weights[name], np.asarray(v, dtype=float), np.cumsum(v)) for name, v in frames["reward"].items()]
    terms.sort(key=lambda term: abs(term[3][-1]), reverse=True)  # Largest episode contribution first.
    step = np.sum([term[2] for term in terms], axis=0) if terms else np.zeros(len(frames["t"]))
    total = (step, np.cumsum(step))

    rec.log("rewards", rr.TextDocument.from_fields(media_type=rr.MediaType.MARKDOWN), static=True)
    rec.send_columns("rewards", indexes=times, columns=rr.TextDocument.columns(
        text=[_table(terms, total, i) for i in range(len(step))]))
    colours = {name: SERIES[i % len(SERIES)] for i, name in enumerate(sorted(frames["reward"]))}  # Stable across episodes.
    lines = [(f"terms/{rr.escape_entity_path_part(name)}", rr.SeriesLines(colors=colours[name], names=name), s, c)
             for name, _, s, c in terms]
    lines.append(("total", rr.SeriesLines(colors=TOTAL, widths=2.5, names="total"), *total))
    for path, style, s, c in lines:
        for root, values in (("reward", s), ("reward_cum", c)):
            rec.log(f"{root}/{path}", style, static=True)
            rec.send_columns(f"{root}/{path}", indexes=times, columns=rr.Scalars.columns(scalars=values))


def segment_id(ep):
    return f"{ep['scenario']}_ep{ep['episode']}"


def write_recording(ep, path):
    """One episode as one recording; its recording id becomes the segment id in the dataset."""
    rec = rr.RecordingStream(ep["policy"], recording_id=segment_id(ep))
    rec.save(path)
    try:
        rec.send_recording_name(f"{ep['checkpoint']}/{ep['scenario']}/ep{ep['episode']}")
        _pitch(rec, ep["field"])
        _play(rec, ep["frames"], ep["robots"])
        _rewards(rec, ep["frames"], ep["reward_weights"])
        _turn(rec, ep["frames"].get("trace"), ep["frames"]["t"])
    finally:
        rec.disconnect()


def _convert(source, target):
    """Episode JSON to recording; returns the field for the layout."""
    ep = read_episode(source)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")  # Evaluation and a running viewer may both build it.
    write_recording(ep, tmp)
    tmp.replace(target)
    return ep["field"]


def prepare(eval_dir: Path, workers: int | None = None) -> Path:
    """Write the missing or outdated episode recordings and the layout into `<eval dir>/replay/`."""
    out = Path(eval_dir) / REPLAY
    out.mkdir(exist_ok=True)
    stamp = out / "format"
    if not stamp.exists() or stamp.read_text().strip() != FORMAT:
        for old in out.glob("*.rrd"):
            old.unlink()
    todo = []
    for source in sorted(Path(eval_dir).glob("episodes/*/*.json")):
        target = out / f"{source.parent.name}_ep{source.stem}.rrd"
        if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
            todo.append((source, target))
    field = None
    if len(todo) > 1:
        with ProcessPoolExecutor(min(workers or os.cpu_count() or 1, len(todo)), mp_context=get_context("spawn")) as pool:
            fields = list(pool.map(_convert, *zip(*todo)))  # Waits for all of them.
        field = fields[0]
    elif todo:
        field = _convert(*todo[0])
    if field is None and not (out / LAYOUT).exists():
        sources = sorted(Path(eval_dir).glob("episodes/*/*.json"))
        field = read_episode(sources[0])["field"] if sources else None
    if field is not None:
        _blueprint(field).save("soccer_eval", out / LAYOUT)
    stamp.write_text(FORMAT + "\n")
    return out


def find_evals(roots: list[Path]) -> list[Path]:
    """Evaluation directories (those with episodes/*/*.json) at or below each root."""
    found = set()
    for root in roots:
        candidates = [root] if (root / "episodes").is_dir() else [p.parent for p in root.rglob("episodes") if p.is_dir()]
        found.update(d.resolve() for d in candidates if any(d.glob("episodes/*/*.json")))
    return sorted(found)


def dataset_name(eval_dir: Path) -> str:
    """`<policy> <run> <evaluation>` for <policy>/<run>/eval/<evaluation>; Rerun allows only [A-Za-z0-9 _.:-]."""
    parts = [eval_dir.name]
    if eval_dir.parent.name == "eval":
        run = eval_dir.parent.parent
        parts = [run.parent.name, run.name, eval_dir.name]
    return re.sub(r"[^A-Za-z0-9 _.:-]", "_", " ".join(parts))


def expand(dirs: list[Path]) -> list[Path]:
    """Evaluations below the given directories; error if there are none."""
    result = find_evals(dirs)
    if not result:
        raise ValueError(f"No evaluations found in {', '.join(map(str, dirs))}. Run `subpolicies eval` first.")
    return result


class Catalog:
    """Keeps a Rerun data server in step with the evaluations below `roots`."""

    def __init__(self, url, roots):
        from rerun import catalog

        self.catalog, self.roots = catalog, roots
        self.client = _connect(catalog, url)
        self.datasets, self.registered = {}, {}

    def sync(self):
        # Newest evaluations first: the server loads every file it registers, about 2 s per 120 episodes.
        for eval_dir in sorted(find_evals(self.roots), key=lambda d: (d / "episodes").stat().st_mtime, reverse=True):
            replay = prepare(eval_dir)
            files = {p: p.stat().st_mtime for p in sorted(replay.glob("*.rrd"))}
            changed = [p for p, mtime in files.items() if self.registered.get(p) != mtime]
            if not changed:
                continue
            dataset = self.datasets.get(eval_dir)
            if dataset is None:
                name = dataset_name(eval_dir)
                dataset = self.datasets[eval_dir] = self.client.create_dataset(name)
                dataset.register_blueprint((replay / LAYOUT).resolve().as_uri())
                print(f"Dataset {name}: {len(files)} episodes", flush=True)
            dataset.register([p.resolve().as_uri() for p in changed],
                             on_duplicate=self.catalog.OnDuplicateSegmentLayer.REPLACE).wait()
            self.registered.update({p: files[p] for p in changed})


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
