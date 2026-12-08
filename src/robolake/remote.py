"""Look at public Hugging Face datasets without downloading them.

- Only public, non-gated datasets with an open license are read (anonymous unless a server sets ROBOLAKE_HF_TOKEN).
- A few episodes are sampled, spread evenly across the dataset, never the whole thing.
- MCAP files keep a summary (topics, counts, time range) at the END of the file, so it can be read with
  HTTP range requests: a few hundred KB instead of the full recording.
- LeRobot datasets (a meta/info.json at the top) are read from their metadata, and only the numeric
  columns of their Parquet data files; their videos are never downloaded.
"""

import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import pyarrow as pa
import pyarrow.parquet as pq
from mcap.reader import make_reader

from robolake.ingest.lerobot_reader import (
    EPISODE_COLUMNS,
    LeRobotEpisode,
    LeRobotInfo,
    episodes_from_jsonl,
    episodes_from_v3,
)

HUB_PREFIXES = ("https://huggingface.co/datasets/", "http://huggingface.co/datasets/", "hf://datasets/", "datasets/")
EPISODE_SUFFIXES = (".mcap",)
RANGE_BLOCK = 256 * 1024  # bytes fetched per range request
MAX_LISTED_FILES = 20_000

# Open licenses only (free to use, share and adapt). Non-commercial and "other"/"unknown" licenses are refused.
OPEN_LICENSES = {
    "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "mpl-2.0",
    "cc0-1.0", "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
    "odc-by", "odbl", "pddl", "cdla-permissive-1.0", "cdla-permissive-2.0", "cdla-sharing-1.0",
    "gpl-3.0", "lgpl-3.0", "afl-3.0", "ecl-2.0", "artistic-2.0",
}


class RemoteAccessError(Exception):
    """The dataset can't (or mustn't) be read: private, gated, not openly licensed, or not found."""


class LicenseError(RemoteAccessError):
    """The dataset is public but has no open license."""


@dataclass(frozen=True)
class DatasetRef:
    repo_id: str
    revision: str | None = None
    subfolder: str = ""


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int


@dataclass
class LeRobotRemote:
    """A LeRobot dataset on the Hub: its info, its episode index, and what reading them cost."""

    info: LeRobotInfo
    episodes: list[LeRobotEpisode]
    bytes_fetched: int
    data_bytes: int  # total size of the Parquet data files (videos not included)


@dataclass
class RemoteDataset:
    ref: DatasetRef
    license: str | None
    episodes: list[RemoteFile] = field(default_factory=list)  # MCAP episodes
    lerobot: LeRobotRemote | None = None  # set instead for a LeRobot dataset

    @property
    def kind(self) -> str:
        return "lerobot" if self.lerobot else "mcap"

    @property
    def total_bytes(self) -> int:
        return self.lerobot.data_bytes if self.lerobot else sum(e.size for e in self.episodes)


class Hub(Protocol):
    """What robolake needs from the Hub. Tests swap in a fake that reads local files."""

    def info(self, ref: DatasetRef) -> Any: ...
    def list_files(self, ref: DatasetRef) -> Iterable[RemoteFile]: ...
    def open(self, ref: DatasetRef, path: str) -> BinaryIO: ...
    def download(self, ref: DatasetRef, path: str, dest_dir: Path) -> Path: ...


RATE_LIMITED = "Hugging Face is limiting requests right now. Please try again in a minute."


class HubSource:
    """Read access to the Hugging Face Hub.

    Anonymous by default (token=False). A server can set ROBOLAKE_HF_TOKEN so that its requests count against its
    own account's rate limit instead of a shared cloud IP address. Private and gated datasets are still refused by
    open_dataset, with or without a token.
    """

    def __init__(self) -> None:
        from huggingface_hub import HfApi, HfFileSystem
        from huggingface_hub.utils import logging as hub_logging

        hub_logging.set_verbosity_error()  # robolake prints its own messages
        self.token: str | bool = os.environ.get("ROBOLAKE_HF_TOKEN") or False
        self.api = HfApi(token=self.token)
        self.fs = HfFileSystem(token=self.token)

    def info(self, ref: DatasetRef) -> Any:
        from huggingface_hub.utils import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        try:
            return self.api.dataset_info(ref.repo_id, revision=ref.revision)
        except GatedRepoError as e:
            raise RemoteAccessError(f"{ref.repo_id} is gated: robolake only reads open datasets") from e
        except RevisionNotFoundError as e:
            raise RemoteAccessError(f"revision {ref.revision!r} not found in {ref.repo_id}") from e
        except RepositoryNotFoundError as e:
            raise RemoteAccessError(f"{ref.repo_id} was not found, or it is private") from e
        except HfHubHTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                raise RemoteAccessError(RATE_LIMITED) from e
            raise

    def list_files(self, ref: DatasetRef) -> Iterator[RemoteFile]:
        from huggingface_hub.hf_api import RepoFile

        items = self.api.list_repo_tree(
            ref.repo_id, path_in_repo=ref.subfolder or None, recursive=True, repo_type="dataset",
            revision=ref.revision,
        )
        for item in items:
            if isinstance(item, RepoFile):
                yield RemoteFile(item.path, item.size)

    def open(self, ref: DatasetRef, path: str) -> BinaryIO:
        return self.fs.open(f"datasets/{ref.repo_id}/{path}", "rb", block_size=RANGE_BLOCK, revision=ref.revision)

    def download(self, ref: DatasetRef, path: str, dest_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()  # robolake prints its own progress
        local = hf_hub_download(ref.repo_id, path, repo_type="dataset", revision=ref.revision, local_dir=dest_dir,
                                token=self.token)
        return Path(local)


def parse_dataset_ref(text: str) -> DatasetRef:
    """Accept 'owner/name', 'hf://datasets/owner/name', or a browser URL (including /tree/<rev>/<folder>)."""
    rest = text.strip()
    for prefix in HUB_PREFIXES:
        if rest.startswith(prefix):
            rest = rest[len(prefix):]
            break
    parts = [p for p in rest.split("?")[0].split("/") if p]
    if len(parts) < 2 or not all(re.fullmatch(r"[\w.-]+", p) for p in parts[:2]):
        raise ValueError(f"not a Hugging Face dataset: {text!r} (expected owner/name or a huggingface.co URL)")
    repo_id = "/".join(parts[:2])
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        return DatasetRef(repo_id, revision=parts[3], subfolder="/".join(parts[4:]))
    return DatasetRef(repo_id)


def open_dataset(text: str, hub: Hub | None = None, *, allow_any_license: bool = False) -> RemoteDataset:
    """Check that a dataset may be read, then list its episodes: MCAP files, or a LeRobot dataset's index."""
    hub = hub or HubSource()
    ref = parse_dataset_ref(text)
    info = hub.info(ref)
    if getattr(info, "private", False):
        raise RemoteAccessError(f"{ref.repo_id} is private: robolake only reads public datasets")
    if getattr(info, "gated", False):
        raise RemoteAccessError(f"{ref.repo_id} is gated: robolake only reads open datasets")
    license_id = dataset_license(info)
    if not allow_any_license and license_id not in OPEN_LICENSES:
        raise LicenseError(
            f"{ref.repo_id} has license {license_id or 'none'!r}, not an open license; "
            "robolake only reads openly licensed datasets (e.g. apache-2.0, mit, cc-by-4.0, cc0-1.0)"
        )

    files = []
    for i, f in enumerate(hub.list_files(ref)):
        if i >= MAX_LISTED_FILES:
            break
        files.append(f)
    prefix = f"{ref.subfolder.strip('/')}/" if ref.subfolder.strip("/") else ""
    if any(f.path == f"{prefix}meta/info.json" for f in files):
        return RemoteDataset(ref, license_id, lerobot=_open_lerobot(hub, ref, files, prefix))

    episodes = [f for f in files if f.path.lower().endswith(EPISODE_SUFFIXES)]
    if not episodes:
        raise RemoteAccessError(
            f"no MCAP episodes or LeRobot dataset found in {ref.repo_id}/{ref.subfolder}".rstrip("/")
        )
    return RemoteDataset(ref, license_id, sorted(episodes, key=lambda e: e.path))


def _open_lerobot(hub: Hub, ref: DatasetRef, files: list[RemoteFile], prefix: str) -> LeRobotRemote:
    """Read only the metadata of a LeRobot dataset: meta/info.json and the episode index."""
    fetched = 0
    with hub.open(ref, f"{prefix}meta/info.json") as f:
        counter = _CountingReader(f)
        info = LeRobotInfo.from_json(counter.read())
        fetched += _fetched(f, counter)

    if info.is_v3:
        tables = []
        for path in sorted(f.path for f in files if f.path.startswith(f"{prefix}meta/episodes/")
                           and f.path.endswith(".parquet")):
            table, n = read_parquet(hub, ref, path, EPISODE_COLUMNS)
            tables.append(table)
            fetched += n
        if not tables:
            raise RemoteAccessError("LeRobot v3 dataset without meta/episodes/*.parquet")
        episodes = episodes_from_v3(pa.concat_tables(tables, promote_options="default"), info)
    else:
        with hub.open(ref, f"{prefix}meta/episodes.jsonl") as f:
            counter = _CountingReader(f)
            episodes = episodes_from_jsonl(counter.read().decode(), info)
            fetched += _fetched(f, counter)

    sizes = {f.path: f.size for f in files}
    frames_per_file = Counter()
    for e in episodes:
        e.data_path = prefix + e.data_path
        frames_per_file[e.data_path] += e.length
    for e in episodes:  # an episode's share of its data file, for download budgets
        e.size = round(sizes.get(e.data_path, 0) * e.length / max(frames_per_file[e.data_path], 1))
    data_bytes = sum(sizes.get(path, 0) for path in frames_per_file)
    return LeRobotRemote(info, episodes, fetched, data_bytes)


def read_parquet(hub: Hub, ref: DatasetRef, path: str, columns: list[str]) -> tuple[pa.Table, int]:
    """Read only some columns of a remote Parquet file (range requests); returns the table and bytes fetched."""
    with hub.open(ref, path) as f:
        counter = _CountingReader(f)
        parquet = pq.ParquetFile(counter)
        present = [c for c in columns if c in parquet.schema_arrow.names]
        table = parquet.read(columns=present)
        return table, _fetched(f, counter)


def dataset_license(info: Any) -> str | None:
    """The license id from the dataset card (tags like 'license:apache-2.0')."""
    for tag in getattr(info, "tags", None) or []:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1].lower()
    card = getattr(info, "card_data", None)
    value = getattr(card, "license", None) if card is not None else None
    if isinstance(value, list):
        value = value[0] if value else None
    return value.lower() if isinstance(value, str) else None


@dataclass
class Sample:
    chosen: list[RemoteFile]
    skipped: dict[str, str]  # path -> reason (picked, but over the total budget)
    too_large: int = 0  # episodes left out because they are larger than max_file_bytes

    @property
    def total_bytes(self) -> int:
        return sum(e.size for e in self.chosen)


def sample_episodes(
    episodes: list[RemoteFile], n: int = 10, *, max_bytes: int | None = None, max_file_bytes: int | None = None
) -> Sample:
    """Pick up to n episodes spread evenly across the dataset (first, last and in between).

    Optional limits for downloads: episodes larger than max_file_bytes are left out before picking,
    so the picks are spread over the episodes that fit; max_bytes caps the total.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    fitting = [e for e in episodes if max_file_bytes is None or e.size <= max_file_bytes]
    count = len(fitting)
    if count <= n:
        picks = list(range(count))
    elif n == 1:
        picks = [0]
    else:
        picks = sorted({round(i * (count - 1) / (n - 1)) for i in range(n)})

    chosen: list[RemoteFile] = []
    skipped: dict[str, str] = {}
    used = 0
    for i in picks:
        episode = fitting[i]
        if max_bytes is not None and used + episode.size > max_bytes:
            skipped[episode.path] = f"over the {max_bytes / 1e6:.0f} MB budget"
        else:
            chosen.append(episode)
            used += episode.size
    return Sample(chosen, skipped, too_large=len(episodes) - count)


def format_size(n: int) -> str:
    if n < 1e6:
        return f"{n / 1e3:.0f} KB"
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def short_names(paths: list[str], width: int = 44) -> dict[str, str]:
    """Drop the folders and file name that all paths share, keep what tells episodes apart, fit it to width."""
    parts = [p.split("/") for p in paths]
    if len(parts) > 1:
        while all(len(p) > 1 for p in parts) and len({p[0] for p in parts}) == 1:
            parts = [p[1:] for p in parts]
        while all(len(p) > 1 for p in parts) and len({p[-1] for p in parts}) == 1:
            parts = [p[:-1] for p in parts]
    names = ["/".join(p) for p in parts]
    return {path: name if len(name) <= width else name[: width - 1] + "…" for path, name in zip(paths, names)}


@dataclass
class EpisodeSummary:
    path: str
    size: int
    duration_s: float
    messages: int
    topics: dict[str, str]  # topic -> message type
    bytes_fetched: int  # how much of the file was actually transferred


def remote_summary(dataset: RemoteDataset, episode: RemoteFile, hub: Hub | None = None) -> EpisodeSummary | None:
    """Read only the summary section at the end of a remote MCAP file. None if the file has no summary."""
    hub = hub or HubSource()
    with hub.open(dataset.ref, episode.path) as f:
        counter = _CountingReader(f)
        summary = make_reader(counter).get_summary()
        fetched = _fetched(f, counter)
    if summary is None or summary.statistics is None:
        return None
    stats = summary.statistics
    topics = {c.topic: summary.schemas[c.schema_id].name for c in summary.channels.values()}
    duration = (stats.message_end_time - stats.message_start_time) / 1e9
    return EpisodeSummary(episode.path, episode.size, duration, stats.message_count, topics, fetched)


def _fetched(f: BinaryIO, counter: "_CountingReader") -> int:
    """Remote files report what was really transferred (whole range blocks); local files report bytes read."""
    return getattr(getattr(f, "cache", None), "total_requested_bytes", None) or counter.bytes


class _CountingReader:
    """Wraps a file and counts the bytes read through it."""

    def __init__(self, f: BinaryIO) -> None:
        self.f = f
        self.bytes = 0

    def read(self, n: int = -1) -> bytes:
        data = self.f.read(n)
        self.bytes += len(data)
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.f.seek(offset, whence)

    def tell(self) -> int:
        return self.f.tell()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    @property
    def closed(self) -> bool:
        return self.f.closed