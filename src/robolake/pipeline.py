"""Run the whole robolake pipeline in one call: ingest -> align -> validate (-> build episode)."""

from dataclasses import dataclass
from pathlib import Path

from robolake.align.timeline import AlignResult, align
from robolake.ingest.mcap_reader import IngestResult, read_mcap
from robolake.schema import RobotConfig, Role
from robolake.store.lerobot_v3 import EpisodeData, build_episode
from robolake.validate.quality import QualityReport, Thresholds, validate


@dataclass
class PipelineResult:
    ingest: IngestResult
    aligned: AlignResult
    report: QualityReport
    episode: EpisodeData | None
    fps: float


def run_pipeline(
    mcap_path: str | Path,
    config: RobotConfig,
    *,
    fps: float | None = None,
    tolerance_ms: float = 100.0,
    reference: str | None = None,
    thresholds: Thresholds | None = None,
    build: bool = True,
    trim_idle: bool = True,
    episode_id: str | None = None,
) -> PipelineResult:
    """Read, align and validate one recording; optionally build the LeRobot episode.

    By default frames follow the first camera's own timestamps (see docs/05-alignment.md),
    so that camera's images are never stale, and fps follows that camera's rate.
    """
    if reference is None:
        cameras = config.by_role(Role.CAMERA)
        reference = cameras[0].name if cameras else None
    if fps is None:
        ref = next((s for s in config.streams if s.name == reference), None)
        fps = ref.nominal_hz if ref and ref.nominal_hz else 15.0

    ingest = read_mcap(mcap_path, config, episode_id=episode_id)
    aligned = align(ingest, config, fps=fps, tolerance_ms=tolerance_ms, reference=reference)
    report = validate(ingest, aligned, config, thresholds)
    episode = build_episode(ingest, aligned, config, trim_idle=trim_idle) if build else None
    return PipelineResult(ingest=ingest, aligned=aligned, report=report, episode=episode, fps=fps)