from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..labels import mimic_primary_label

REPORT_COLUMNS = tuple(f"report_{index}" for index in range(18))


def measurement_columns() -> list[str]:
    base = ["subject_id", "study_id", "cart_id", "ecg_time", "bandwidth", "filtering"]
    intervals = [
        "rr_interval",
        "p_onset",
        "p_end",
        "qrs_onset",
        "qrs_end",
        "t_end",
        "p_axis",
        "qrs_axis",
        "t_axis",
    ]
    return base + list(REPORT_COLUMNS) + intervals


def load_measurements(
    root: str | Path, usecols: list[str] | None = None, nrows: int | None = None
) -> pd.DataFrame:
    path = Path(root) / "machine_measurements.csv"
    return pd.read_csv(
        path, usecols=usecols or measurement_columns(), nrows=nrows, low_memory=False
    )


def load_record_list(root: str | Path, nrows: int | None = None) -> pd.DataFrame:
    path = Path(root) / "record_list.csv"
    return pd.read_csv(path, nrows=nrows)


def canonical(measurements: pd.DataFrame) -> pd.DataFrame:
    reports = measurements[list(REPORT_COLUMNS)]
    frame = pd.DataFrame(
        {
            "record_id": measurements["study_id"].astype(str),
            "patient_id": measurements["subject_id"].astype(str),
            "device": measurements["cart_id"].astype(str),
            "cart": measurements["cart_id"].astype(str),
            "site": "bidmc",
            "acquisition": (
                measurements["bandwidth"].fillna("na").astype(str)
                + "|"
                + measurements["filtering"].fillna("na").astype(str)
            ),
            "label": mimic_primary_label(reports),
            "timestamp": pd.to_datetime(measurements["ecg_time"]),
        }
    )
    return frame.reset_index(drop=True)


def waveform_path(root: str | Path, subject_id: int, study_id: int) -> Path:
    root = Path(root)
    return root / f"files/p{int(subject_id) // 1000}/p{int(subject_id)}/s{int(study_id)}/{int(study_id)}.hea"


def load_signals(root: str | Path, subjects: list[int], studies: list[int], leads: int = 12) -> np.ndarray:
    try:
        import wfdb
    except ImportError as error:
        raise ImportError(
            "signal loading requires the optional dependency group: pip install -e '.[signals]'"
        ) from error
    records = []
    for subject, study in zip(subjects, studies):
        path = waveform_path(root, subject, study)
        record = wfdb.rdrecord(str(path.with_suffix("")), channels=list(range(leads)))
        records.append(np.asarray(record.p_signal, dtype=np.float32))
    return np.stack(records)


def interval_spans(measurements: pd.DataFrame) -> dict[str, np.ndarray]:
    spans = {
        "P": np.stack(
            [measurements["p_onset"].to_numpy(), measurements["p_end"].to_numpy()], axis=1
        ),
        "QRS": np.stack(
            [measurements["qrs_onset"].to_numpy(), measurements["qrs_end"].to_numpy()], axis=1
        ),
        "T": np.stack(
            [measurements["qrs_end"].to_numpy(), measurements["t_end"].to_numpy()], axis=1
        ),
    }
    return {name: np.nan_to_num(values, nan=0.0).astype(int) for name, values in spans.items()}
