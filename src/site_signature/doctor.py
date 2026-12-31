from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRECTORIES = {
    ".git",
    ".cache",
    "node_modules",
    "__pycache__",
    "site-packages",
    "dist-packages",
    ".venv",
    "venv",
    "proc",
    "sys",
    "dev",
}

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".7z")
MIN_ARCHIVE_BYTES = 100_000


@dataclass(frozen=True)
class Marker:
    files: tuple[str, ...] = ()
    directories: tuple[str, ...] = ()
    min_directories: int = 1
    exclude_files: tuple[str, ...] = ()


MARKERS: dict[str, Marker] = {
    "ptbxl": Marker(files=("ptbxl_database.csv", "scp_statements.csv")),
    "ptbxl_plus": Marker(
        directories=("fiducial_points", "features", "median_beats"),
        exclude_files=("ptbxl_database.csv",),
    ),
    "mimic_iv_ecg": Marker(files=("machine_measurements.csv", "record_list.csv")),
    "chapman_shaoxing": Marker(
        files=("ConditionNames_SNOMED-CT.csv", "RECORDS"), directories=("WFDBRecords",)
    ),
    "code15": Marker(files=("exams.csv",)),
    "physionet2020": Marker(
        directories=("ptb-xl", "cpsc_2018", "georgia", "ptb"), min_directories=2
    ),
}

RECORD_COUNTERS: dict[str, str] = {
    "ptbxl": "ptbxl_database.csv",
    "mimic_iv_ecg": "machine_measurements.csv",
    "code15": "exams.csv",
}

FILE_COUNTERS: dict[str, tuple[str, str]] = {
    "chapman_shaoxing": ("WFDBRecords", ".hea"),
}


@dataclass
class Dataset:
    name: str
    path: str
    files: list[str] = field(default_factory=list)
    directories: list[str] = field(default_factory=list)
    records: int | None = None
    records_source: str = ""
    size_bytes: int = 0
    size_truncated: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Inventory:
    root: str
    datasets: list[Dataset] = field(default_factory=list)
    archives: list[str] = field(default_factory=list)
    scanned_directories: int = 0
    truncated: bool = False


def _count_lines(path: Path, cap: int = 5_000_000) -> int:
    total = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            total += block.count(b"\n")
            if total >= cap:
                return cap
    return total


def _count_files(directory: Path, suffix: str, cap: int = 60_000) -> int:
    total = 0
    for _, _, filenames in os.walk(directory):
        for name in filenames:
            if name.endswith(suffix):
                total += 1
        if total >= cap:
            return cap
    return total


def _directory_size(directory: Path, cap_entries: int = 200_000) -> tuple[int, bool]:
    total = 0
    seen = 0
    for base, subdirectories, filenames in os.walk(directory):
        subdirectories[:] = [name for name in subdirectories if name not in SKIP_DIRECTORIES]
        for name in filenames:
            try:
                total += (Path(base) / name).stat().st_size
            except OSError:
                continue
            seen += 1
            if seen >= cap_entries:
                return total, True
    return total, False


def scan(root: str | Path, max_depth: int = 5, max_directories: int = 40_000) -> Inventory:
    root = Path(root)
    inventory = Inventory(root=str(root))
    if not root.exists():
        raise FileNotFoundError(root)
    for base, subdirectories, filenames in os.walk(root):
        relative_depth = len(Path(base).relative_to(root).parts)
        if relative_depth >= max_depth:
            subdirectories[:] = []
        subdirectories[:] = [
            name for name in subdirectories if name not in SKIP_DIRECTORIES and not name.startswith(".")
        ]
        inventory.scanned_directories += 1
        if inventory.scanned_directories >= max_directories:
            inventory.truncated = True
            break
        present_files = set(filenames)
        present_directories = set(subdirectories)
        for name, marker in MARKERS.items():
            if any(entry in present_files for entry in marker.exclude_files):
                continue
            matched_files = [entry for entry in marker.files if entry in present_files]
            matched_directories = [
                entry for entry in marker.directories if entry in present_directories
            ]
            has_directories = len(matched_directories) >= max(marker.min_directories, 1)
            if not matched_files and not has_directories:
                continue
            dataset = Dataset(
                name=name,
                path=str(Path(base)),
                files=matched_files,
                directories=matched_directories,
            )
            if name in RECORD_COUNTERS:
                candidate = Path(base) / RECORD_COUNTERS[name]
                dataset.records = max(_count_lines(candidate) - 1, 0)
                dataset.records_source = RECORD_COUNTERS[name]
            if name in FILE_COUNTERS:
                directory, suffix = FILE_COUNTERS[name]
                dataset.records = _count_files(Path(base) / directory, suffix)
                dataset.records_source = f"{directory}/**/{suffix} (capped)"
            dataset.size_bytes, dataset.size_truncated = _directory_size(Path(base))
            if name == "ptbxl" and "records500" in present_directories:
                dataset.notes.append("has 500 Hz waveforms; 100 Hz path assumed by default")
            if name == "ptbxl" and "records100" not in present_directories:
                dataset.notes.append("waveform directories missing: only metadata usable")
            if name == "mimic_iv_ecg" and "files" in present_directories:
                dataset.notes.append("waveforms present under files/")
            if name == "code15":
                dataset.notes.append("exam-level identifiers only: no patient-disjoint splits")
            inventory.datasets.append(dataset)
        for name in filenames:
            lowered = name.lower()
            if not lowered.endswith(ARCHIVE_SUFFIXES) or len(inventory.archives) >= 50:
                continue
            candidate = Path(base) / name
            try:
                if candidate.stat().st_size < MIN_ARCHIVE_BYTES:
                    continue
            except OSError:
                continue
            inventory.archives.append(str(candidate))
    return inventory


def render_markdown(inventory: Inventory) -> str:
    lines = [
        f"# Data inventory: {inventory.root}",
        "",
        f"Directories scanned: {inventory.scanned_directories}"
        + (" (scan truncated)" if inventory.truncated else ""),
        "",
    ]
    if not inventory.datasets:
        lines.append("No known dataset layout found.")
    else:
        lines += [
            "| dataset | path | records | size (GB) | evidence | notes |",
            "|---|---|---:|---:|---|---|",
        ]
        for dataset in inventory.datasets:
            size = f"{dataset.size_bytes / 1e9:.2f}" + ("*" if dataset.size_truncated else "")
            records = "?" if dataset.records is None else f"{dataset.records:,}"
            evidence = ", ".join(dataset.files + dataset.directories)
            lines.append(
                f"| {dataset.name} | `{dataset.path}` | {records} | {size} | {evidence} | "
                f"{'; '.join(dataset.notes)} |"
            )
        lines.append("")
        lines.append("`*` size estimate truncated by the entry cap.")
    if inventory.archives:
        lines += ["", "Archives found (extract before use):"]
        lines += [f"- `{archive}`" for archive in inventory.archives]
    lines += ["", "## Suggested commands", ""]
    for dataset in inventory.datasets:
        if dataset.name == "ptbxl":
            lines.append(f"site-signature gates --dataset ptbxl --data-root '{dataset.path}'")
        if dataset.name == "mimic_iv_ecg":
            lines.append(f"site-signature gates --dataset mimic --data-root '{dataset.path}'")
    return "\n".join(lines) + "\n"
