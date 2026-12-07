"""Charts for robolake reports, as self-contained SVG (no dependencies, no JavaScript).

SVG renders inside markdown on GitHub, opens in any browser, and can be inlined in a web page.
Colors are CSS variables with a dark-mode variant, so a chart follows the viewer's light/dark setting.
Every mark has a <title>, which browsers show as a tooltip when the SVG is opened or inlined.

Three charts:
- timeline_svg:     when each stream delivered data, and where the gaps are (late vs missing)
- trajectories_svg: each joint over time, state and action together
- checks_svg:       episodes x checks across a dataset scan, at a glance
"""

import itertools
import math
import re
from collections.abc import Sequence
from html import escape

import polars as pl

from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import RobotConfig, Role, StreamSpec
from robolake.validate.quality import QualityReport, Status, Thresholds

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
STYLE = f"""<style>
  svg {{ font-family: {FONT}; }}
  .surface {{ fill: #ffffff; }}
  .ink {{ fill: #191919; }} .ink2 {{ fill: #666666; }}
  .grid {{ stroke: #e7e7e7; }} .axis {{ stroke: #c2c2c2; }}
  .present {{ fill: #84b9f3; }} .break {{ fill: #ffffff; }}
  .late {{ fill: #fbb315; }} .missing {{ fill: #dc3c3d; }}
  .pass {{ fill: #efefef; }} .warn {{ fill: #fbb315; }} .fail {{ fill: #dc3c3d; }}
  .on-warn {{ fill: #0b0b0b; }} .on-fail {{ fill: #ffffff; }}
  .state {{ stroke: #257de0; }} .action {{ stroke: #f47230; }}
  @media (prefers-color-scheme: dark) {{
    .surface {{ fill: #191919; }}
    .ink {{ fill: #efefef; }} .ink2 {{ fill: #9c9c9c; }}
    .grid {{ stroke: #303030; }} .axis {{ stroke: #474747; }}
    .present {{ fill: #1757ac; }} .break {{ fill: #191919; }}
    .pass {{ fill: #383838; }}
    .state {{ stroke: #338ced; }} .action {{ stroke: #e76624; }}
  }}
</style>"""


# --- shared helpers -------------------------------------------------------------------------------------------

def _svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join([
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
         f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">'),
        f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',
        STYLE,
        f'<rect class="surface" width="{width}" height="{height}"/>',
        *body,
        "</svg>",
    ])


def _text(x: float, y: float, text: str, cls: str = "ink2", size: int = 12, anchor: str = "start",
          weight: str = "normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(text)}</text>')


def _clip(text: str, chars: int) -> str:
    return text if len(text) <= chars else text[: chars - 1] + "…"


def _clip_middle(text: str, chars: int) -> str:
    """Shorten from the middle, keeping the prefix ('action.') and the end, where names often differ ('_left')."""
    if len(text) <= chars:
        return text
    head = text.split(".")[0] + "." if "." in text else ""
    if len(head) > chars // 2:
        head = text[: chars // 3]
    tail = text[-(chars - len(head) - 1):]
    cut = next((i for i, ch in enumerate(tail[:8]) if ch in "._/"), None)
    return head + "…" + (tail[cut + 1:] if cut is not None else tail)  # start the end part on a whole word


def _labels(names: list[str], chars: int) -> list[str]:
    """Short labels that stay distinct: cut the end, and the middle only where two labels would otherwise match."""
    labels = [_clip(n, chars) for n in names]
    taken = {label: labels.count(label) for label in labels}
    return [_clip_middle(n, chars) if taken[label] > 1 else label for n, label in zip(names, labels)]


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values covering [lo, hi]."""
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    first = math.ceil(lo / step) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step) + 1)]


def _fmt(v: float) -> str:
    return f"{v:g}" if abs(v) >= 0.01 or v == 0 else f"{v:.2e}"


def _times(ingest: IngestResult) -> dict[str, list[int]]:
    """stream -> sorted sensor times (ns), cameras included."""
    frames = [pl.from_arrow(ingest.numeric.select(["stream", "t_ns"]))]
    if ingest.cameras.num_rows:
        frames.append(pl.from_arrow(ingest.cameras.select(["stream", "t_ns"])))
    df = pl.concat(frames).sort("t_ns")
    return {name: group["t_ns"].to_list() for (name,), group in df.group_by("stream", maintain_order=True)}


# --- 1. stream timeline -----------------------------------------------------------------------------------------

GAP_RANK = {"break": 0, "late": 1, "missing": 2}


def _gap_marks(spec: StreamSpec, ts: list[int], period_ns: float, factor: float, within: bool,
               x) -> list[dict]:
    """Gaps longer than factor x period, as pixel spans. Spans that touch are merged into one mark.

    within: the stream's frame_gaps check passed, so its gaps are drawn as plain breaks, not as status colors.
    """
    marks: list[dict] = []
    for a, b in itertools.pairwise(ts):
        gap = b - a
        if gap <= factor * period_ns:
            continue
        missing = int(gap / period_ns + 0.25) - 1
        cls = "break" if within else ("missing" if missing >= 1 else "late")
        ga, gb = x(a), x(b)
        if gb - ga < 2:
            ga, gb = (ga + gb) / 2 - 1, (ga + gb) / 2 + 1
        if marks and ga <= marks[-1]["x1"]:
            m = marks[-1]
            m.update(x1=max(m["x1"], gb), end=b, count=m["count"] + 1, missing=m["missing"] + max(missing, 0),
                     longest=max(m["longest"], gap),
                     cls=max(m["cls"], cls, key=GAP_RANK.__getitem__))
        else:
            marks.append({"x0": ga, "x1": gb, "start": a, "end": b, "count": 1, "missing": max(missing, 0),
                          "longest": gap, "cls": cls})
    return marks


def _gap_title(name: str, m: dict, t0: int, within: bool) -> str:
    lost = f"~{m['missing']} missing" if m["missing"] else "late, nothing missing"
    if m["count"] == 1:
        text = f"{name}: {m['longest'] / 1e6:.1f} ms gap at {(m['start'] - t0) / 1e9:.2f} s ({lost})"
    else:
        text = (f"{name}: {m['count']} gaps from {(m['start'] - t0) / 1e9:.2f} to {(m['end'] - t0) / 1e9:.2f} s, "
                f"longest {m['longest'] / 1e6:.1f} ms ({lost})")
    return text + (" — within tolerance, check passed" if within else "")


def timeline_svg(ingest: IngestResult, config: RobotConfig, title: str, thresholds: Thresholds | None = None,
                 statuses: dict[str, Status] | None = None, width: int = 760) -> str:
    """One lane per stream: where data arrived, and where it stopped for longer than 1.5x the expected period.

    statuses: each stream's frame_gaps result. In a stream whose check passed, gaps are drawn as small breaks in
    the bar, so the chart agrees with the report; otherwise they are late (amber) or missing messages (red).
    Gaps narrower than a pixel are widened to 2 px so a single lost frame stays visible.
    """
    t = thresholds or Thresholds()
    statuses = statuses or {}
    times = _times(ingest)
    streams = [s for s in config.streams if times.get(s.name)]
    if not streams:
        raise ValueError("no data to chart")
    t0 = min(times[s.name][0] for s in streams)
    t1 = max(times[s.name][-1] for s in streams)
    duration = max((t1 - t0) / 1e9, 1e-9)

    label_w, right, top, lane = 250, 20, 78, 24
    plot_w = width - label_w - right
    height = top + lane * len(streams) + 44
    bottom = top + lane * len(streams)

    def x(t_ns: int) -> float:
        return label_w + (t_ns - t0) / 1e9 / duration * plot_w

    lanes, used, issues = [], set(), 0
    labels = _labels([s.name for s in streams], 37)
    for row, spec in enumerate(streams):
        ts = times[spec.name]
        y = top + row * lane
        lanes.append(f'<text x="{label_w - 10}" y="{y + 13}" class="ink2" font-size="11" text-anchor="end">'
                     f'{escape(labels[row])}<title>{escape(spec.name)} · {escape(spec.topic)}'
                     '</title></text>')
        x0, x1 = x(ts[0]), max(x(ts[-1]), x(ts[0]) + 2)
        lanes.append(f'<rect class="present" x="{x0:.1f}" y="{y + 4}" width="{x1 - x0:.1f}" height="12" rx="2">'
                     f'<title>{escape(spec.name)}: {len(ts)} messages, '
                     f'{(ts[-1] - ts[0]) / 1e9:.1f} s</title></rect>')
        if not spec.nominal_hz or len(ts) < 2:
            continue
        within = statuses.get(spec.name) is Status.PASS
        for m in _gap_marks(spec, ts, 1e9 / spec.nominal_hz, t.gap_factor, within, x):
            used.add(m["cls"])
            issues += m["count"]
            inset = 4 if m["cls"] == "break" else 2  # a break cuts the bar; status marks stand out of it
            lanes.append(f'<rect class="{m["cls"]}" x="{m["x0"]:.1f}" y="{y + inset}" '
                         f'width="{m["x1"] - m["x0"]:.1f}" height="{20 - 2 * inset}">'
                         f'<title>{escape(_gap_title(spec.name, m, t0, within))}</title></rect>')

    body = [
        _text(16, 26, title, "ink", 15, weight="600"),
        _text(16, 46, "When each stream delivered data. Marked spans: gaps longer than 1.5× the expected period."),
    ]
    legend = [("present", "data"), ("late", "! late (1.5–2 periods)"), ("missing", "✕ missing messages")]
    if "break" in used:
        legend.append(("break", "isolated gaps, check passed"))
    legend_x = 16
    for cls, label in legend:
        if cls == "break":
            body.append(f'<rect class="present" x="{legend_x}" y="58" width="12" height="10" rx="2"/>'
                        f'<rect class="break" x="{legend_x + 5}" y="58" width="2" height="10"/>')
        else:
            body.append(f'<rect class="{cls}" x="{legend_x}" y="58" width="12" height="10" rx="2"/>')
        body.append(_text(legend_x + 17, 67, label, size=11))
        legend_x += 32 + 6.2 * len(label)

    for tick in _nice_ticks(0, duration, 6):
        xt = label_w + tick / duration * plot_w
        body.append(f'<line class="grid" x1="{xt:.1f}" y1="{top - 6}" x2="{xt:.1f}" y2="{bottom}" stroke-width="1"/>')
        body.append(_text(xt, bottom + 16, f"{tick:g} s", size=11, anchor="middle"))
    body.append(f'<line class="axis" x1="{label_w}" y1="{bottom}" x2="{width - right}" y2="{bottom}"/>')
    body.extend(lanes)

    desc = f"Timeline of {len(streams)} streams over {duration:.1f} s with {issues} gaps marked."
    return _svg(width, height, title, desc, body)


# --- 2. joint trajectories --------------------------------------------------------------------------------------

def _downsample(ts: list[float], vs: list[float], buckets: int) -> tuple[list[float], list[float]]:
    """Keep the min and max of each time bucket, so spikes survive while the point count stays small."""
    if len(ts) <= 2 * buckets:
        return ts, vs
    t0, t1 = ts[0], ts[-1]
    out_t, out_v = [], []
    start = 0
    for b in range(buckets):
        edge = t0 + (t1 - t0) * (b + 1) / buckets
        end = start
        while end < len(ts) and (ts[end] <= edge or b == buckets - 1):
            end += 1
        if end > start:
            seg = range(start, end)
            lo = min(seg, key=lambda i: vs[i] if not math.isnan(vs[i]) else math.inf)
            hi = max(seg, key=lambda i: vs[i] if not math.isnan(vs[i]) else -math.inf)
            for i in sorted({lo, hi}):
                out_t.append(ts[i])
                out_v.append(vs[i])
        start = end
    return out_t, out_v


def _path(points: list[tuple[float, float]]) -> str:
    """Polyline as an SVG path; NaN values break the line instead of drawing to zero."""
    parts, pen_down = [], False
    for px, py in points:
        if math.isnan(py):
            pen_down = False
            continue
        parts.append(f"{'L' if pen_down else 'M'}{px:.1f},{py:.1f}")
        pen_down = True
    return " ".join(parts)


def _words(topic: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", topic.lower()) if w}


def _matching_action(state: StreamSpec, actions: list[StreamSpec]) -> StreamSpec | None:
    """The action that commands the same arm as the state: most topic words in common (e.g. 'right', 'arm').

    On a two-armed robot, plotting one arm's state against the other arm's commands would be misleading.
    """
    if not actions:
        return None
    return max(actions, key=lambda a: len(_words(a.topic) & _words(state.topic)))


Series = tuple[list[float], list[list[float]]]  # times (s from the state's start), values per message


def _pair_actions(state: StreamSpec, names: list[str] | None, joints: int, actions: list[StreamSpec],
                  data: dict[str, Series]) -> list[tuple[StreamSpec, int] | None]:
    """For each state joint, the action stream and index that commands it, or None.

    By joint name when both sides have names: a two-armed robot often has one state with every joint and one
    command topic per arm. Otherwise one action with the same number of joints, from the same arm.
    """
    usable = [a for a in actions if a.name in data]
    by_topic = sorted(usable, key=lambda a: -len(_words(a.topic) & _words(state.topic)))  # same arm first
    if names:
        by_name: dict[str, tuple[StreamSpec, int]] = {}
        for a in by_topic:
            if a.names and len(a.names) == len(data[a.name][1][0]):
                for k, n in enumerate(a.names):
                    by_name.setdefault(n, (a, k))
        pairs = [by_name.get(n) for n in names]
        if any(pairs):
            return pairs
    action = _matching_action(state, [a for a in usable if len(data[a.name][1][0]) == joints])
    return [(action, j) for j in range(joints)] if action else [None] * joints


def _range(values: list[float]) -> tuple[float, float] | None:
    finite = [v for v in values if not math.isnan(v)]
    return (min(finite), max(finite)) if finite else None


def trajectories_svg(ingest: IngestResult, config: RobotConfig, title: str, max_joints: int = 6,
                     min_span: float = 0.02, width: int = 760) -> str:
    """Small multiples, one panel per joint: the measured state and the commanded action on one shared time axis.

    With more joints than panels, the ones that move most are shown. A panel's y-axis spans at least min_span
    (0.02 rad is about 1 degree), so encoder noise is drawn as the flat line it is rather than stretched into motion;
    the exact range is in each line's hover text.
    """
    state = next((s for s in config.streams if s.role is Role.STATE), None)
    if state is None:
        raise ValueError("no state stream")
    df = pl.from_arrow(ingest.numeric.select(["stream", "t_ns", "values"]))
    state_df = df.filter(pl.col("stream") == state.name).sort("t_ns")
    if state_df.is_empty():
        raise ValueError("no state data")

    t0 = state_df["t_ns"][0]
    state_t = [(t - t0) / 1e9 for t in state_df["t_ns"].to_list()]
    state_values = state_df["values"].to_list()
    joints = len(state_values[0])
    valid_names = state.names if state.names and len(state.names) == joints else None
    names = valid_names or [f"joint {i}" for i in range(joints)]

    actions = [s for s in config.streams if s.role is Role.ACTION]
    data: dict[str, Series] = {}
    for a in actions:
        adf = df.filter(pl.col("stream") == a.name).sort("t_ns")
        if not adf.is_empty():
            data[a.name] = ([(t - t0) / 1e9 for t in adf["t_ns"].to_list()], adf["values"].to_list())
    pairs = _pair_actions(state, valid_names, joints, actions, data)

    motion = [(r[1] - r[0]) if (r := _range([v[j] for v in state_values])) else 0.0 for j in range(joints)]
    shown = sorted(sorted(range(joints), key=lambda j: -motion[j])[:max_joints])  # most-moving, in joint order
    used = list(dict.fromkeys(p[0].name for j in shown if (p := pairs[j])))
    t_end = max([state_t[-1], *(data[a][0][-1] for a in used)]) or 1e-9

    cols = 2 if len(shown) > 1 else 1
    rows = math.ceil(len(shown) / cols)
    top, gap_x, gap_y, panel_h, left_pad = 86, 28, 40, 110, 50
    panel_w = (width - 32 - gap_x * (cols - 1)) / cols
    height = top + rows * (panel_h + gap_y) + 10

    unit = f" ({state.unit})" if state.unit and state.unit != "unknown" else ""
    against = f" vs {used[0]}" if len(used) == 1 else f" vs {len(used)} action streams" if used else ""
    subtitle = f"{state.name}{unit}{against}, per joint"
    if joints > len(shown):
        subtitle += f" · {len(shown)} most-moving of {joints} joints shown"
    if max(motion, default=0.0) < min_span:                              
        subtitle += f" · no joint moves more than {min_span:g}"          
    body = [_text(16, 26, title, "ink", 15, weight="600"), _text(16, 46, subtitle)]
    topics = {a.name: a.topic for a in actions}
    legend = [("state", "state · ", [state.topic])]
    if used:
        legend.append(("action", "action · ", [topics[a] for a in used]))
    lx = 16
    for cls, prefix, names_ in legend:
        room = int((width - 16 - lx - 24) / 6.2) - len(prefix)  # characters that still fit on the line
        label = prefix + (_clip_middle(names_[0], room) if len(names_) == 1 else f"{len(names_)} command topics")
        body.append(f'<line class="{cls}" x1="{lx}" y1="63" x2="{lx + 18}" y2="63" stroke-width="2" '
                    'stroke-linecap="round"/>')
        body.append(f'<text x="{lx + 24}" y="67" class="ink2" font-size="11">{escape(label)}'
                    f'<title>{escape(", ".join(names_))}</title></text>')
        lx += 40 + 6.2 * len(label)

    for slot, j in enumerate(shown):
        col, row = slot % cols, slot // cols
        px0 = 16 + col * (panel_w + gap_x) + left_pad
        py0 = top + row * (panel_h + gap_y)
        pw, ph = panel_w - left_pad, panel_h - 22
        series = [("state", state.name, state_t, [v[j] for v in state_values])]
        if pairs[j]:  # drawn first, so the state line stays visible where the two coincide
            action, k = pairs[j]
            series.insert(0, ("action", action.name, data[action.name][0], [v[k] for v in data[action.name][1]]))
        ranges = [r for *_, vs in series if (r := _range(vs))]
        lo, hi = (min(r[0] for r in ranges), max(r[1] for r in ranges)) if ranges else (0.0, 1.0)
        if hi - lo < min_span:
            mid = (lo + hi) / 2
            lo, hi = mid - min_span / 2, mid + min_span / 2
        pad = (hi - lo) * 0.08
        lo, hi = lo - pad, hi + pad

        def sx(tv: float, px0: float = px0, pw: float = pw) -> float:
            return px0 + tv / t_end * pw

        def sy(v: float, py0: float = py0, ph: float = ph, lo: float = lo, hi: float = hi) -> float:
            return py0 + 18 + (hi - v) / (hi - lo) * ph

        body.append(_text(px0 - left_pad, py0 + 10, _clip_middle(names[j], 30), "ink", 12, weight="600"))
        for tick in _nice_ticks(lo, hi, 3):
            gy = sy(tick)
            body.append(f'<line class="grid" x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}"/>')
            body.append(_text(px0 - 6, gy + 4, _fmt(tick), size=10, anchor="end"))
        body.append(f'<line class="axis" x1="{px0:.1f}" y1="{py0 + 18 + ph:.1f}" x2="{px0 + pw:.1f}" '
                    f'y2="{py0 + 18 + ph:.1f}"/>')
        for tick in _nice_ticks(0, t_end, 4):
            body.append(_text(sx(tick), py0 + 18 + ph + 14, f"{tick:g} s", size=10, anchor="middle"))
        for cls, stream, ts, vs in series:
            r = _range(vs)
            span = f", {_fmt(r[0])} to {_fmt(r[1])}" if r else ""
            dt, dv = _downsample(ts, vs, int(pw / 2))
            body.append(f'<path class="{cls}" d="{_path([(sx(a), sy(b)) for a, b in zip(dt, dv)])}" fill="none" '
                        f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round">'
                        f'<title>{escape(names[j])} · {escape(stream)}: {len(vs)} samples{span}</title></path>')

    desc = f"{len(shown)} line charts, one per joint, of {state.name}"
    if used:
        desc += " and the commanded action"
    return _svg(width, int(height), title, desc, body)


# --- 3. checks across a dataset --------------------------------------------------------------------------------

def checks_svg(rows: Sequence[tuple[str, dict[str, tuple[Status, str]] | None]], title: str, width: int = 760) -> str:
    """Episodes (rows) x checks (columns). A cell shows the worst result of that check across the episode's streams.

    rows: (episode name, {check: (worst status, detail)}), or None for an episode that could not be read.
    Status is never color alone: warn cells carry "!", fail cells "✕", unreadable episodes say so.
    """
    checks = sorted({c for _, cells in rows if cells for c in cells})
    if not checks:
        raise ValueError("no checks to chart")
    label_w, cell_w, cell_h, header_h = 240, 30, 20, 120
    top = 70 + header_h
    grid_w = len(checks) * (cell_w + 2)
    width = max(width, label_w + grid_w + 24)
    height = top + len(rows) * (cell_h + 2) + 24

    body = [_text(16, 26, title, "ink", 15, weight="600"),
            _text(16, 46, "Worst result of each check per episode, across all of the episode's streams.")]
    lx = 16
    for cls, glyph, label in (("pass", "", "pass"), ("warn", "!", "warn"), ("fail", "✕", "fail or unreadable")):
        body.append(f'<rect class="{cls}" x="{lx}" y="56" width="16" height="14" rx="2"/>')
        if glyph:
            body.append(_text(lx + 8, 67, glyph, f"on-{cls}", 10, "middle", "700"))
        body.append(_text(lx + 22, 67, label, size=11))
        lx += 40 + 6.2 * len(label)

    for i, check in enumerate(checks):
        cx = label_w + i * (cell_w + 2) + cell_w / 2
        body.append(f'<text x="{cx:.1f}" y="{top - 8}" class="ink2" font-size="11" '
                    f'transform="rotate(-45 {cx:.1f} {top - 8})">{escape(check)}</text>')

    for r, (name, cells) in enumerate(rows):
        y = top + r * (cell_h + 2)
        body.append(_text(label_w - 10, y + 14, _clip(name, 36), anchor="end", size=11))
        if cells is None:
            body.append(f'<rect class="fail" x="{label_w}" y="{y}" width="{grid_w - 2}" height="{cell_h}" rx="2">'
                        f'<title>{escape(name)}: could not be read</title></rect>')
            body.append(_text(label_w + 8, y + 14, "✕ could not be read", "on-fail", 11, weight="600"))
            continue
        for i, check in enumerate(checks):
            status, detail = cells.get(check, (Status.PASS, "not run"))
            cls = {"pass": "pass", "warn": "warn", "fail": "fail"}[str(status)]
            x0 = label_w + i * (cell_w + 2)
            body.append(f'<rect class="{cls}" x="{x0}" y="{y}" width="{cell_w}" height="{cell_h}" rx="2">'
                        f'<title>{escape(name)} · {escape(check)}: {status} — {escape(detail)}</title></rect>')
            glyph = {"warn": "!", "fail": "✕"}.get(cls)
            if glyph:
                body.append(_text(x0 + cell_w / 2, y + 14, glyph, f"on-{cls}", 11, "middle", "700"))

    desc = f"Grid of {len(rows)} episodes by {len(checks)} checks."
    return _svg(width, height, title, desc, body)


def check_cells(report: QualityReport) -> dict[str, tuple[Status, str]]:
    """{check: (worst status, which streams)} for one episode's report."""
    from robolake.validate.quality import SEVERITY

    cells: dict[str, tuple[Status, list[str]]] = {}
    for c in report.checks:
        status, streams = cells.get(c.check, (Status.PASS, []))
        if c.status is not Status.PASS:
            streams = streams + [c.stream]
        cells[c.check] = (max(status, c.status, key=SEVERITY.__getitem__), streams)
    return {check: (s, ", ".join(streams) or "all streams pass") for check, (s, streams) in cells.items()}


def episode_charts(ingest: IngestResult, config: RobotConfig, name: str, prefix: str = "",
                   report: QualityReport | None = None) -> dict[str, str]:
    """{file name: SVG} for one episode: its stream timeline and its joint trajectories (when there is a state).

    With the episode's report, the timeline draws the gaps of streams that passed frame_gaps as plain breaks.
    """
    statuses = {c.stream: c.status for c in report.checks if c.check == "frame_gaps"} if report else None
    charts = {}
    try:
        charts[f"{prefix}timeline.svg"] = timeline_svg(ingest, config, f"Stream timeline — {name}",
                                                       statuses=statuses)
    except ValueError:
        pass  # nothing to draw
    try:
        charts[f"{prefix}joints.svg"] = trajectories_svg(ingest, config, f"Joint trajectories — {name}")
    except ValueError:
        pass
    return charts