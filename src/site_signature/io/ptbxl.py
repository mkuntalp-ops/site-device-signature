from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..labels import ptbxl_primary_label, ptbxl_superclasses

DEVICE_SPLIT_PATTERN = r"\s+"


def load_metadata(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    metadata = pd.read_csv(
        root / "ptbxl_database.csv", index_col="ecg_id", parse_dates=["recording_date"]
    )
    metadata["superclasses"] = metadata["scp_codes"].map(ptbxl_superclasses)
    metadata["label"] = metadata["scp_codes"].map(ptbxl_primary_label)
    metadata["device_family"] = (
        metadata["device"].fillna("unknown").str.split(DEVICE_SPLIT_PATTERN).str[0].str.strip()
    )
    metadata["site_code"] = metadata["site"]
    return metadata


def canonical(metadata: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "record_id": metadata.index.astype(str),
            "patient_id": metadata["patient_id"].astype(str),
            "device": metadata["device_family"].astype(str),
            "cart": metadata["device_family"].astype(str),
            "site": metadata["site_code"].astype(str),
            "acquisition": metadata["device_family"].astype(str)
            + "|"
            + metadata["device"].astype(str),
            "label": metadata["label"].astype(str),
            "timestamp": pd.to_datetime(metadata["recording_date"]),
        }
    )
    if "strat_fold" in metadata.columns:
        frame["official_fold"] = metadata["strat_fold"].astype(int).to_numpy()
    return frame.reset_index(drop=True)


def waveform_path(root: str | Path, filename: str) -> Path:
    return Path(root) / f"{str(filename).strip()}.hea"


def load_signals(root: str | Path, filenames: list[str], leads: int = 12) -> np.ndarray:
    try:
        import wfdb
    except ImportError as error:
        raise ImportError(
            "signal loading requires the optional dependency group: pip install -e '.[signals]'"
        ) from error
    root = Path(root)
    records = []
    for filename in filenames:
        record = wfdb.rdrecord(str(root / str(filename).strip()), channels=list(range(leads)))
        records.append(np.asarray(record.p_signal, dtype=np.float32))
    return np.stack(records)
