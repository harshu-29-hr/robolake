import math
import xml.etree.ElementTree as ET

import pyarrow as pa
import pytest
from typer.testing import CliRunner

from robolake.autoconfig import suggest_config
from robolake.cli import app
from robolake.ingest.mcap_reader import IngestResult
from robolake.pipeline import run_pipeline
from robolake.schema import RobotConfig, Role, StreamSpec
from robolake.sim import SimConfig, simulate
from robolake.validate.quality import Status
from robolake.viz import (
    _downsample,
    _gap_marks,
    _labels,
    _path,
    check_cells,
    checks_svg,
    timeline_svg,
    trajectories_svg,
)

SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    """The simulator drops one camera frame (frame 40): the timeline must show exactly that."""
    path = simulate(tmp_path_factory.mktemp("viz") / "sim.mcap", SimConfig(seconds=6))
    config = suggest_config(path).config
    return path, config, run_pipeline(path, config, build=False)


def rects(svg: str, cls: str) -> list[ET.Element]:
    """Data marks of one class. Legend swatches share the class but have no hover title, so they are left out."""
    return [r for r in ET.fromstring(svg).iter(f"{SVG}rect")
            if r.get("class") == cls and r.find(f"{SVG}title") is not None]


def test_timeline_marks_the_dropped_frame(sim):
    _, config, result = sim
    svg = timeline_svg(result.ingest, config, "timeline")
    missing = rects(svg, "missing")
    assert len(missing) == 1 and len(rects(svg, "late")) == 0
    assert "observation.images.camera" in missing[0].find(f"{SVG}title").text  # hover text names the stream
    assert len(rects(svg, "present")) == len(config.streams)


def test_trajectories_draw_state_and_action_per_joint(sim):
    _, config, result = sim
    svg = trajectories_svg(result.ingest, config, "joints", max_joints=4)
    paths = [p.get("class") for p in ET.fromstring(svg).iter(f"{SVG}path")]
    assert paths.count("state") == 4 and paths.count("action") == 4
    assert "4 most-moving of 6 joints shown" in svg  # never silently drop data


def test_downsample_keeps_spikes():
    ts = [i / 1000 for i in range(10_000)]
    vs = [0.0] * 10_000
    vs[5_123] = 9.0
    dt, dv = _downsample(ts, vs, 100)
    assert len(dt) <= 200 and max(dv) == 9.0


def test_nan_breaks_the_line_instead_of_drawing_to_zero():
    assert _path([(0, 1), (1, math.nan), (2, 3)]) == "M0.0,1.0 M2.0,3.0"


def test_checks_grid_never_uses_color_alone(sim):
    _, _, result = sim
    cells = check_cells(result.report)
    assert cells["frame_gaps"][0] == Status.WARN and "observation.images.camera" in cells["frame_gaps"][1]
    svg = checks_svg([("episode 0", cells), ("episode 1", None)], "checks")
    assert "!" in svg and "could not be read" in svg
    ET.fromstring(svg)  # well-formed


def test_validate_writes_charts_into_the_report(sim, tmp_path):
    path, _, _ = sim
    result = CliRunner().invoke(app, ["validate", str(path), "--report-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    markdown = (tmp_path / "quality.md").read_text()
    assert "![timeline](timeline.svg)" in markdown and "![joints](joints.svg)" in markdown
    ET.parse(tmp_path / "timeline.svg")


def test_state_is_paired_with_the_action_of_the_same_arm(abc_like):
    """ABC-130k style: if the right arm is the state, the chart must use the right arm's actions."""
    from robolake.schema import Role
    from robolake.viz import _matching_action

    config = suggest_config(abc_like).config
    state = next(s for s in config.streams if s.role is Role.STATE)
    right_state = state.model_copy(update={"topic": "/right-arm-state"})
    actions = [s for s in config.streams if s.role is Role.ACTION]
    assert _matching_action(right_state, actions).topic == "/right-arm-action"
    assert _matching_action(state.model_copy(update={"topic": "/left-arm-state"}), actions).topic == "/left-arm-action"


def fake_ingest(streams: dict[str, list[list[float]]], hz: float = 100.0) -> IngestResult:
    """A tiny recording: each stream gets one message per period, with the given values."""
    rows = [(name, int(i * 1e9 / hz), v) for name, values in streams.items() for i, v in enumerate(values)]
    numeric = pa.table({"stream": [r[0] for r in rows], "t_ns": [r[1] for r in rows], "values": [r[2] for r in rows]})
    return IngestResult(numeric=numeric, cameras=pa.table({"stream": pa.array([], pa.string()),
                                                           "t_ns": pa.array([], pa.int64())}))


def paths(svg: str) -> dict[str, list[str]]:
    """{class: [path data]} of the plotted lines."""
    out: dict[str, list[str]] = {}
    for p in ET.fromstring(svg).iter(f"{SVG}path"):
        out.setdefault(p.get("class"), []).append(p.get("d"))
    return out


def test_long_names_keep_the_part_that_tells_them_apart():
    robotis = _labels(["action.leader_joint_trajectory_command_broadcaster_left",
                       "action.leader_joint_trajectory_command_broadcaster_right"], 32)
    assert robotis[0] != robotis[1] and robotis[0].startswith("action.") and robotis[0].endswith("_left")
    franka = _labels(["action.garmi_left_desired_joint_states", "action.garmi_right_desired_joint_states"], 32)
    assert franka == ["action.garmi_left_desired_joint…", "action.garmi_right_desired_join…"]  # differ early


def test_gaps_of_a_stream_that_passed_are_breaks_not_alarms(sim):
    """A check that passed must not be painted red: the chart has to agree with the report."""
    _, config, result = sim
    passed = {s.name: Status.PASS for s in config.streams}
    svg = timeline_svg(result.ingest, config, "timeline", statuses=passed)
    assert rects(svg, "missing") == [] and len(rects(svg, "break")) == 1
    assert "check passed" in rects(svg, "break")[0].find(f"{SVG}title").text


def test_gaps_that_touch_on_screen_become_one_mark():
    spec = StreamSpec(name="other.gripper", role=Role.OTHER, topic="/gripper", nominal_hz=100)
    ts = [0, 25_000_000, 50_000_000, 60_000_000, 1_000_000_000]  # two short gaps that touch on screen, then a long one
    marks = _gap_marks(spec, ts, 1e7, 1.5, within=False, x=lambda t: t / 1e7)
    assert [m["count"] for m in marks] == [2, 1]
    assert marks[0]["cls"] == "missing" and marks[1]["missing"] == 93


def test_encoder_noise_is_drawn_flat_and_the_joints_that_move_are_shown():
    state = StreamSpec(name="observation.state", role=Role.STATE, topic="/joint_states",
                       names=["noisy", "still", "moving"], unit="rad")
    config = RobotConfig(robot_type="t", streams=[state])
    values = [[4.4e-4 if i % 2 else 4.35e-4, 0.5, i / 100] for i in range(200)]
    svg = trajectories_svg(fake_ingest({"observation.state": values}), config, "joints", max_joints=2)
    assert "2 most-moving of 3 joints shown" in svg and ">still<" not in svg
    assert "no joint moves" not in svg  # the third joint moves 2 rad
    noisy = paths(svg)["state"][0]
    ys = [float(point.split(",")[1]) for point in noisy.replace("M", "L").split("L") if point]
    assert max(ys) - min(ys) < 1  # less than a pixel of wiggle
    assert "4.35e-04 to 4.40e-04" in svg  # the exact range is still in the hover text


def test_one_state_is_paired_with_each_arms_command_by_joint_name():
    """ROBOTIS style: one /joint_states with both arms, one command topic per arm."""
    streams = [
        StreamSpec(name="observation.state", role=Role.STATE, topic="/joint_states",
                   names=["arm_l_joint1", "arm_r_joint1", "head_joint"], unit="rad"),
        StreamSpec(name="action.left", role=Role.ACTION, topic="/leader/left/joint_trajectory",
                   names=["arm_l_joint1"], unit="rad"),
        StreamSpec(name="action.right", role=Role.ACTION, topic="/leader/right/joint_trajectory",
                   names=["arm_r_joint1"], unit="rad"),
    ]
    ingest = fake_ingest({"observation.state": [[i / 50, -i / 50, 0.0] for i in range(100)],
                          "action.left": [[i / 50] for i in range(100)],
                          "action.right": [[-i / 50] for i in range(100)]})
    svg = trajectories_svg(ingest, RobotConfig(robot_type="t", streams=streams), "joints")
    lines = paths(svg)
    assert len(lines["state"]) == 3 and len(lines["action"]) == 2  # the head has no command, so no orange line
    assert "vs 2 action streams" in svg and "action · 2 command topics" in svg



def test_legend_stays_inside_the_chart():
    """Franka topics are long: the action legend is shortened to fit, keeping the end of the topic."""
    long = "/garmi/left/franka_robot_state_broadcaster/"
    streams = [StreamSpec(name="observation.state", role=Role.STATE, topic=long + "measured_joint_states", unit="rad"),
               StreamSpec(name="action.desired", role=Role.ACTION, topic=long + "desired_joint_states", unit="rad")]
    ingest = fake_ingest({"observation.state": [[i / 50] for i in range(100)],
                          "action.desired": [[0.5] for _ in range(100)]})
    svg = trajectories_svg(ingest, RobotConfig(robot_type="t", streams=streams), "joints")
    legend = next(t for t in ET.fromstring(svg).iter(f"{SVG}text") if (t.text or "").startswith("action · "))
    assert legend.text.endswith("desired_joint_states")
    assert float(legend.get("x")) + 6.2 * len(legend.text) <= 760 - 16  # ends before the right edge