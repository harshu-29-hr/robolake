"""HTML for the web app: a dataset scan, or one uploaded recording, with the charts inline.

Everything that comes from a dataset (names, topics, check messages, errors) is escaped, so a dataset cannot inject
markup into the page. The SVG charts are robolake's own output and are inlined as they are, so their hover text works.
Page classes start with "rl-" so they never collide with the classes inside the charts.
"""

import itertools
from html import escape

from robolake.remote import format_size
from robolake.scan import DatasetReport, EpisodeOutcome
from robolake.schema import RobotConfig
from robolake.validate.quality import CheckResult, QualityReport, Status

_chart_ids = itertools.count()


def _chart(svg: str) -> str:
    """One inlined chart. Each gets its own title/desc ids, because one page holds many charts."""
    k = next(_chart_ids)
    svg = (svg.replace('aria-labelledby="t d"', f'aria-labelledby="t{k} d{k}"')
              .replace('<title id="t">', f'<title id="t{k}">')
              .replace('<desc id="d">', f'<desc id="d{k}">'))
    return f'<figure class="rl-chart">{svg}</figure>'


GLYPH = {Status.PASS: "✓", Status.WARN: "!", Status.FAIL: "✕"}
LABEL = {Status.PASS: "Pass", Status.WARN: "Warning", Status.FAIL: "Fail"}


def _badge(status: Status) -> str:
    """Status as glyph and word, never color alone."""
    return (f'<span class="rl-badge rl-{status}"><span aria-hidden="true">{GLYPH[status]}</span> '
            f"{LABEL[status]}</span>")


def _facts(pairs: list[tuple[str, str]]) -> str:
    """A short list of labelled facts (already escaped)."""
    return '<dl class="rl-facts">' + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in pairs) + "</dl>"


def _problems(checks: list[CheckResult]) -> str:
    if not checks:
        return '<p class="rl-muted">No issues.</p>'
    rows = "".join(
        f"<tr><td>{_badge(c.status)}</td><td>{escape(c.check)}</td><td><code>{escape(c.stream)}</code></td>"
        f"<td>{escape(c.message)}</td></tr>"
        for c in checks
    )
    return ('<table class="rl-table"><thead><tr><th>Status</th><th>Check</th><th>Stream</th><th>Details</th></tr>'
            f"</thead><tbody>{rows}</tbody></table>")


def _notes(title: str, items: list[str]) -> str:
    if not items:
        return ""
    return f'<h3>{escape(title)}</h3><ul class="rl-notes">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def _episode(i: int, o: EpisodeOutcome, open_: bool) -> str:
    if o.error:
        head = f'{_badge(Status.FAIL)} <b>{escape(o.name)}</b> <span class="rl-muted">could not be read</span>'
        body = f'<p class="rl-error">{escape(o.error)}</p>'
    else:
        issues = f"{len(o.problems)} issue{'s' * (len(o.problems) != 1)}" if o.problems else "no issues"
        head = (f"{_badge(o.status)} <b>{escape(o.name)}</b> <span class=\"rl-muted\">{o.duration_s:.1f} s, "
                f"{o.frames} frames, {format_size(o.size)}, {issues}</span>")
        body = _problems(o.problems) + "".join(_chart(svg) for svg in o.charts.values())
    return f'<details class="rl-episode"{" open" * open_}><summary>{i}. {head}</summary>{body}</details>'


def dataset_html(report: DatasetReport) -> str:
    """The report of a dataset scan: summary, checks grid, then each sampled episode with its charts."""
    repo = "/".join(report.dataset.split("/")[:2])
    sampled = len(report.outcomes)
    parts = [
        '<section class="rl-report">',
        (f'<h2><a href="https://huggingface.co/datasets/{escape(repo)}" target="_blank" rel="noopener">'
         f"{escape(report.dataset)}</a> {_badge(report.status)}</h2>"),
        _facts([("License", escape(report.license or "none")),
                ("Checked", f"{sampled} of {report.episodes_total} episodes"),
                ("Read", escape(report.transfer_note))]),
    ]
    parts.append(_notes("Metadata issues", [escape(m) for m in report.metadata_issues]))

    counts = report.problem_counts()
    if counts:
        rows = "".join(f"<tr><td>{escape(c)}</td><td><code>{escape(s)}</code></td><td>{w}</td><td>{f}</td></tr>"
                       for c, s, w, f in counts)
        parts.append("<h3>Problems across the sample</h3>"
                     '<table class="rl-table"><thead><tr><th>Check</th><th>Stream</th><th>Episodes warned</th>'
                     f"<th>Episodes failed</th></tr></thead><tbody>{rows}</tbody></table>")
    rates = [f"<code>{escape(name)}</code>: " + ", ".join(f"{hz:g} Hz in {n} episode{'s' * (n != 1)}"
                                                         for hz, n in r.items())
             for name, r in report.rate_differences().items()]
    parts.append(_notes("Recording rates that differ between episodes", rates))

    if report.has_checks_chart:
        parts.append(_chart(report.checks_chart()))
    parts.append("<h3>Episodes</h3>")
    first_problem = next((i for i, o in enumerate(report.outcomes) if o.error or o.problems), 0)
    parts += [_episode(i + 1, o, i == first_problem) for i, o in enumerate(report.outcomes)]

    left_out = [f"<code>{escape(path)}</code>: {escape(reason)}" for path, reason in report.not_sampled.items()]
    if report.too_large:
        left_out.insert(0, f"{report.too_large} episodes larger than the per-episode limit")
    parts.append(_notes("Not checked", left_out))
    parts.append(_notes("Streams listed but not checked",
                        [f"<code>{escape(k)}</code>: {escape(v)}" for k, v in report.not_checked.items()]))
    parts.append("</section>")
    return "\n".join(p for p in parts if p)


def recording_html(report: QualityReport, charts: dict[str, str], config: RobotConfig,
                   skipped: dict[str, str] | None = None) -> str:
    """The report of one uploaded recording: the streams robolake detected, the problems, and the charts."""
    failed = [c for c in report.checks if c.status is not Status.PASS]
    passed = len(report.checks) - len(failed)
    streams = "".join(
        f"<tr><td>{escape(s.role.value)}</td><td><code>{escape(s.name)}</code></td><td><code>{escape(s.topic)}</code>"
        f"</td><td>{f'{s.nominal_hz:g} Hz' if s.nominal_hz else ''}</td></tr>"
        for s in config.streams
    )
    parts = [
        '<section class="rl-report">',
        f"<h2>{escape(report.episode_id)} {_badge(report.status)}</h2>",
        _facts([("Checks", f"{passed} of {len(report.checks)} checks passed"),
                ("Streams", f"{len(config.streams)} detected automatically")]),
        "<h3>Problems</h3>", _problems(failed),
        *(_chart(svg) for svg in charts.values()),
        ('<details class="rl-episode"><summary>Streams robolake detected</summary>'
         '<table class="rl-table"><thead><tr><th>Role</th><th>Stream</th><th>Topic</th><th>Rate</th></tr></thead>'
         f"<tbody>{streams}</tbody></table></details>"),
        _notes("Topics skipped", [f"<code>{escape(k)}</code>: {escape(v)}" for k, v in (skipped or {}).items()]),
        "</section>",
    ]
    return "\n".join(p for p in parts if p)