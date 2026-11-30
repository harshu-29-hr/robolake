"""Canonical data model for robolake.

Every input format (MCAP, LeRobot, HDF5) is converted into these structures
before alignment, validation and export.
"""

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

import pyarrow as pa
import yaml
from pydantic import BaseModel, Field, model_validator


class Role(StrEnum):
    """What a stream represents for robot learning."""

    STATE = "state"  # what the robot measured (e.g. joint positions)
    ACTION = "action"  # what the robot was told to do
    CAMERA = "camera"  # image frames
    OTHER = "other"  # kept, but not used for training


class StreamSpec(BaseModel):
    """One logical stream, e.g. the joint positions or a wrist camera."""

    name: str = Field(description="Canonical name, e.g. 'observation.state'")
    role: Role
    topic: str = Field(description="Source topic in the raw log, e.g. '/joint_states'")
    msg_field: str | None = Field(default=None, description="Message field to read, e.g. 'position'")
    names: list[str] | None = Field(default=None, description="Per-dimension names, e.g. joint names")
    unit: str | None = Field(default=None, description="Unit of numeric values, e.g. 'rad'")
    nominal_hz: float | None = Field(default=None, gt=0, description="Expected rate")

    @model_validator(mode="after")
    def check_role_fields(self) -> Self:
        if self.role is Role.CAMERA and (self.names or self.unit):
            raise ValueError(f"camera stream '{self.name}' must not set names or unit")
        if self.role in (Role.STATE, Role.ACTION) and self.unit is None:
            raise ValueError(f"{self.role} stream '{self.name}' must declare a unit")
        return self


class RobotConfig(BaseModel):
    """Maps a robot's raw topics to canonical streams."""

    robot_type: str
    time_source: Literal["header", "log"] = "header"
    streams: list[StreamSpec]

    @model_validator(mode="after")
    def check_streams(self) -> Self:
        names = [s.name for s in self.streams]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"duplicate stream names: {sorted(duplicates)}")
        if not any(s.role is Role.STATE for s in self.streams):
            raise ValueError("config needs at least one state stream")
        return self

    def by_role(self, role: Role) -> list[StreamSpec]:
        return [s for s in self.streams if s.role is role]

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))


# Numeric streams (state, action, other): one row per message.
NUMERIC_SAMPLES = pa.schema(
    [
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("stream", pa.string(), nullable=False),
        pa.field("t_ns", pa.int64(), nullable=False),  # sensor time (header.stamp)
        pa.field("log_ns", pa.int64(), nullable=False),  # recorder time (log_time)
        pa.field("values", pa.list_(pa.float64()), nullable=False),
    ]
)

# Camera streams: one row per frame, image kept in its original encoding.
CAMERA_FRAMES = pa.schema(
    [
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("stream", pa.string(), nullable=False),
        pa.field("t_ns", pa.int64(), nullable=False),
        pa.field("log_ns", pa.int64(), nullable=False),
        pa.field("format", pa.string(), nullable=False),  # e.g. "jpeg", "png"
        pa.field("data", pa.binary(), nullable=False),
    ]
)