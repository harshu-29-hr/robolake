"""Look at public Hugging Face datasets without downloading them.

- Only public, non-gated datasets with an open license are read (anonymous access: no token is ever sent).
- A few episodes are sampled, spread evenly across the dataset, never the whole thing.
- MCAP files keep a summary (topics, counts, time range) at the END of the file, so it can be read with
  HTTP range requests: a few hundred KB instead of the full recording.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Protocol

from mcap.reader import make_reader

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
class RemoteDataset:
    ref: DatasetRef
    license: str | None
    episodes: list[RemoteFile] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(e.size for e in self.episodes)


class Hub(Protocol):
    """What robolake needs from the Hub. Tests swap in a fake that reads local files."""

    def info(self, ref: DatasetRef) -> Any: ...
    def list_files(self, ref: DatasetRef) -> Iterable[RemoteFile]: ...
    def open(self, ref: DatasetRef, path: str) -> BinaryIO: ...


class HubSource:
    """Anonymous access to the Hugging Face Hub (token=False), so only public data can ever be read."""

    def __init__(self) -> None:
        from huggingface_hub import HfApi, HfFileSystem

        self.api = HfApi(token=False)
        self.fs = HfFileSystem(token=False)

    def info(self, ref: DatasetRef) -> Any:
        from huggingface_hub.utils import (
            GatedRepoError,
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
    """Check that a dataset may be read, then list its episode files (nothing is downloaded)."""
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
    
    episodes = []
    for i, f in enumerate(hub.list_files(ref)):
        if i >= MAX_LISTED_FILES:
            break
        if f.path.lower().endswith(EPISODE_SUFFIXES):
            episodes.append(f)
    if not episodes:
        raise RemoteAccessError(f"no MCAP episodes found in {ref.repo_id}/{ref.subfolder}".rstrip("/"))
    return RemoteDataset(ref, license_id, sorted(episodes, key=lambda e: e.path))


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
    skipped: dict[str, str]  # path -> reason

    @property
    def total_bytes(self) -> int:
        return sum(e.size for e in self.chosen)


def sample_episodes(
    episodes: list[RemoteFile], n: int = 10, *, max_bytes: int | None = None, max_file_bytes: int | None = None
) -> Sample:
    """Pick up to n episodes spread evenly across the dataset (first, last and in between).

    Optional limits for downloads: max_file_bytes per episode, max_bytes in total.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    count = len(episodes)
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
        episode = episodes[i]
        if max_file_bytes is not None and episode.size > max_file_bytes:
            skipped[episode.path] = f"larger than {max_file_bytes / 1e6:.0f} MB"
        elif max_bytes is not None and used + episode.size > max_bytes:
            skipped[episode.path] = f"over the {max_bytes / 1e6:.0f} MB budget"
        else:
            chosen.append(episode)
            used += episode.size
    return Sample(chosen, skipped)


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
        # Remote files report what was really fetched (whole range blocks); local files report bytes read.
        fetched = getattr(getattr(f, "cache", None), "total_requested_bytes", None) or counter.bytes
    if summary is None or summary.statistics is None:
        return None
    stats = summary.statistics
    topics = {c.topic: summary.schemas[c.schema_id].name for c in summary.channels.values()}
    duration = (stats.message_end_time - stats.message_start_time) / 1e9
    return EpisodeSummary(episode.path, episode.size, duration, stats.message_count, topics, fetched)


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