"""robolake demo: check the quality of a robot recording in the browser."""

import tempfile
from pathlib import Path

import gradio as gr
import yaml
from PIL import Image

from robolake.pipeline import run_pipeline
from robolake.schema import RobotConfig, Role
from robolake.sim import SimConfig, simulate

SIM_CONFIG = """robot_type: robolake_sim_arm
time_source: header
streams:
  - name: observation.state
    role: state
    topic: /joint_states
    msg_field: position
    names: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
    unit: rad
    nominal_hz: 100
  - name: action
    role: action
    topic: /leader/joint_trajectory
    msg_field: points.0.positions
    names: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
    unit: rad
    nominal_hz: 50
  - name: observation.images.front
    role: camera
    topic: /camera/image/compressed
    nominal_hz: 15
"""


def analyze_simulated(seconds: float, duplicates: bool, dropped_frame: bool, no_stamps: bool, idle_seconds: float):
    sim = SimConfig(
        seconds=seconds,
        idle_seconds=idle_seconds,
        duplicate_states=duplicates,
        dropped_camera_frames=(40,) if dropped_frame else (),
        stamp_commands=not no_stamps,
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = simulate(Path(tmp) / "simulated.mcap", sim)
        return _analyze(path, SIM_CONFIG)


def analyze_upload(mcap_file: str | None, config_text: str):
    if not mcap_file:
        raise gr.Error("Upload an .mcap recording first.")
    return _analyze(Path(mcap_file), config_text)


def _analyze(path: Path, config_text: str):
    try:
        config = RobotConfig.model_validate(yaml.safe_load(config_text))
    except Exception as e:  # show config mistakes to the user instead of crashing
        raise gr.Error(f"Config problem: {e}") from e
    try:
        result = run_pipeline(path, config)
    except Exception as e:
        raise gr.Error(f"Could not process the recording: {e}") from e

    frames = result.episode.frames
    cameras = config.by_role(Role.CAMERA)
    preview = Image.fromarray(frames[len(frames) // 2][cameras[0].name]) if cameras and frames else None
    summary = (
        f"**{len(frames)} training frames** at 15 fps · "
        f"{result.episode.idle_frames_trimmed} idle frames trimmed · "
        f"{sum(result.ingest.duplicates_dropped.values())} duplicate messages dropped"
    )
    return result.report.to_markdown(), summary, preview, result.report.to_dict()


with gr.Blocks(title="robolake") as demo:
    gr.Markdown(
        "# 🤖 robolake\n"
        "Check the quality of a ROS 2 / MCAP robot recording: duplicates, clock problems, dropped frames, "
        "idle time and camera staleness. "
        "[GitHub](https://github.com/harshu-29-hr/robolake) · Apache-2.0"
    )
    with gr.Tab("Try a simulated robot"):
        gr.Markdown(
            "Generate a recording with known problems, then see what robolake catches. "
            "Untick everything to get a clean PASS."
        )
        with gr.Row():
            seconds = gr.Slider(2, 20, value=8, step=1, label="Recording length (s)")
            idle = gr.Slider(0, 5, value=1, step=0.5, label="Idle time at start (s)")
        with gr.Row():
            dup = gr.Checkbox(value=True, label="Duplicate joint messages")
            drop = gr.Checkbox(value=True, label="Drop a camera frame")
            nostamp = gr.Checkbox(value=True, label="Commands without sensor timestamps")
        sim_button = gr.Button("Simulate and check", variant="primary")
    with gr.Tab("Upload your own recording"):
        upload = gr.File(label="MCAP recording (.mcap)", file_types=[".mcap"], type="filepath")
        config_box = gr.Code(value=SIM_CONFIG, language="yaml", label="Topic-map config (edit for your robot)")
        upload_button = gr.Button("Check recording", variant="primary")

    summary_out = gr.Markdown()
    with gr.Row():
        report_out = gr.Markdown()
        preview_out = gr.Image(label="Middle frame of the aligned episode")
    json_out = gr.JSON(label="quality.json")

    outputs = [report_out, summary_out, preview_out, json_out]
    sim_button.click(analyze_simulated, [seconds, dup, drop, nostamp, idle], outputs)
    upload_button.click(analyze_upload, [upload, config_box], outputs)

if __name__ == "__main__":
    demo.launch()