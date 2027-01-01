from __future__ import annotations

from site_signature.labels import (
    ptbxl_multi_hot,
    ptbxl_primary_label,
    ptbxl_superclasses,
    mimic_primary_label,
    mimic_report_label,
)


def test_ptbxl_superclass_mapping() -> None:
    assert ptbxl_superclasses('{"NORM": 100.0, "SR": 0.0}') == {"NORM"}
    assert ptbxl_superclasses('{"IMI": 100.0, "SR": 0.0}') == {"MI"}
    assert ptbxl_superclasses('{"CLBBB": 80.0, "NORM": 30.0}') == {"CD"}
    assert ptbxl_superclasses('{"LVH": 100.0}') == {"HYP"}
    assert ptbxl_superclasses('{"NORM": 100.0, "IMI": 60.0}') == {"NORM", "MI"}


def test_ptbxl_primary_label_collapses_normal() -> None:
    assert ptbxl_primary_label('{"NORM": 100.0, "SR": 0.0}') == "NORM"
    assert ptbxl_primary_label('{"IMI": 100.0}') == "MI"
    assert ptbxl_primary_label('{"SR": 100.0}') == "OTHER"


def test_ptbxl_multi_hot_order() -> None:
    assert ptbxl_multi_hot('{"NORM": 100.0}') == [1, 0, 0, 0, 0]
    assert ptbxl_multi_hot('{"IMI": 100.0, "STTC": 100.0}') == [0, 1, 1, 0, 0]


def test_mimic_report_rules() -> None:
    assert mimic_report_label("Sinus rhythm | Possible right atrial abnormality | Borderline ECG") == "HYP"
    assert mimic_report_label("Normal ECG") == "NORM"
    assert mimic_report_label("Anterior myocardial infarction") == "MI"
    assert mimic_report_label("Left bundle branch block") == "CD"
    assert mimic_report_label("Nonspecific ST-T abnormality") == "STTC"
    assert mimic_report_label("") == "OTHER"


def test_mimic_primary_label_priority() -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "report_0": ["Normal ECG", "Anterior infarct", "Sinus rhythm", None],
            "report_1": [None, "Left bundle branch block", "Left ventricular hypertrophy", None],
        }
    )
    labels = mimic_primary_label(frame).tolist()
    assert labels == ["NORM", "MI", "HYP", "OTHER"]
