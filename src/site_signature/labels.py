from __future__ import annotations

import ast
import re
from typing import Iterable

import pandas as pd

PTBXL_SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")

PTBXL_DIAGNOSTIC_CLASS: dict[str, str] = {
    "NORM": "NORM",
    "IMI": "MI",
    "ASMI": "MI",
    "ILMI": "MI",
    "AMI": "MI",
    "ALMI": "MI",
    "INJAS": "MI",
    "INJAL": "MI",
    "INJIN": "MI",
    "INJLA": "MI",
    "LMI": "MI",
    "IPLMI": "MI",
    "IPMI": "MI",
    "STTC": "STTC",
    "NST_": "STTC",
    "ISC_": "STTC",
    "ISCAL": "STTC",
    "ISCIN": "STTC",
    "ISCIL": "STTC",
    "ISCAS": "STTC",
    "ISCLA": "STTC",
    "ANEUR": "STTC",
    "STD_": "STTC",
    "STE_": "STTC",
    "LNGQT": "STTC",
    "IRBBB": "CD",
    "IVCD": "CD",
    "CRBBB": "CD",
    "CLBBB": "CD",
    "ILBBB": "CD",
    "LAFB": "CD",
    "LPFB": "CD",
    "WPW": "CD",
    "1AVB": "CD",
    "2AVB": "CD",
    "3AVB": "CD",
    "IVCD ": "CD",
    "LVH": "HYP",
    "RVH": "HYP",
    "LAO/LAE": "HYP",
    "RAO/RAE": "HYP",
    "SEHYP": "HYP",
}

MIMIC_REPORT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("MI", ("infarct", "myocardial infarction", "anterior injury", "st elevation")),
    ("STTC", ("st-t", "t wave", "ischemi", "nonspecific st", "st depression", "repolariz")),
    ("CD", ("bundle branch", "av block", "intraventricular conduction", "fascicular", "conduction delay")),
    ("HYP", ("hypertroph", "atrial enlargement", "atrial abnormality")),
)


def ptbxl_superclasses(scp_codes: str | dict[str, float], min_score: float = 50.0) -> set[str]:
    if isinstance(scp_codes, str):
        try:
            codes = ast.literal_eval(scp_codes)
        except (ValueError, SyntaxError):
            return set()
    else:
        codes = scp_codes
    found = {
        PTBXL_DIAGNOSTIC_CLASS[key]
        for key, value in codes.items()
        if key in PTBXL_DIAGNOSTIC_CLASS and float(value) >= min_score
    }
    return found


def ptbxl_primary_label(scp_codes: str | dict[str, float], min_score: float = 50.0) -> str:
    supers = ptbxl_superclasses(scp_codes, min_score)
    if supers == {"NORM"}:
        return "NORM"
    if not supers:
        return "OTHER"
    non_norm = sorted(supers - {"NORM"})
    return non_norm[0]


def ptbxl_multi_hot(scp_codes: Iterable, classes: Iterable[str] = PTBXL_SUPERCLASSES) -> list[int]:
    supers = ptbxl_superclasses(scp_codes) if not isinstance(scp_codes, dict) else ptbxl_superclasses(scp_codes)
    return [1 if name in supers else 0 for name in classes]


def mimic_report_label(report_text: str) -> str:
    text = (report_text or "").lower()
    if not text.strip():
        return "OTHER"
    for label, needles in MIMIC_REPORT_RULES:
        if any(needle in text for needle in needles):
            return label
    if "normal ecg" in text or "normal sinus rhythm" in text or "otherwise normal" in text:
        return "NORM"
    return "OTHER"


def mimic_primary_label(report_columns: pd.DataFrame | pd.Series, n_report_columns: int = 5) -> pd.Series:
    if isinstance(report_columns, pd.Series):
        text = report_columns.fillna("").astype(str)
    else:
        columns = list(report_columns.columns)[:n_report_columns]
        if not columns:
            return pd.Series("OTHER", index=report_columns.index)
        text = report_columns[columns[0]].fillna("").astype(str)
        for column in columns[1:]:
            text = text + " | " + report_columns[column].fillna("").astype(str)
    labels = pd.Series("OTHER", index=text.index, dtype="object")
    for label, needles in reversed(MIMIC_REPORT_RULES):
        pattern = "|".join(re.escape(needle) for needle in needles)
        mask = text.str.contains(pattern, case=False, regex=True, na=False)
        labels[mask] = label
    normal_pattern = "normal ecg|normal sinus rhythm|otherwise normal"
    labels[(labels == "OTHER") & text.str.contains(normal_pattern, case=False, regex=True, na=False)] = "NORM"
    return labels


def harmonise_label_set(labels: Iterable[str], mapping: dict[str, str] | None = None) -> pd.Series:
    series = pd.Series(list(labels), dtype="object")
    if mapping:
        series = series.map(lambda v: mapping.get(v, v))
    return series
