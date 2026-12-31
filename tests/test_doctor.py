from __future__ import annotations

from pathlib import Path

from site_signature.doctor import render_markdown, scan


def test_scan_finds_known_layouts(tmp_path: Path) -> None:
    ptbxl = tmp_path / "kioxia" / "ptbxl"
    (ptbxl / "records100").mkdir(parents=True)
    (ptbxl / "records500").mkdir()
    (ptbxl / "ptbxl_database.csv").write_text("ecg_id,patient_id\n1,10\n2,10\n3,11\n")
    (ptbxl / "scp_statements.csv").write_text("statement\nNORM\n")
    (ptbxl / "records100" / "00001_lr.hea").write_text("x")

    mimic = tmp_path / "kioxia" / "mimic-iv-ecg"
    (mimic / "files").mkdir(parents=True)
    (mimic / "machine_measurements.csv").write_text("subject_id,study_id\n1,2\n3,4\n")
    (mimic / "record_list.csv").write_text("subject_id\n1\n")

    code15 = tmp_path / "kioxia" / "code15"
    code15.mkdir(parents=True)
    (code15 / "exams.csv").write_text("exam_id\n1\n2\n3\n")

    archive = tmp_path / "kioxia" / "chapman.zip"
    archive.write_bytes(b"PK\x03\x04" + b"0" * 200_000)

    inventory = scan(tmp_path)
    names = {dataset.name for dataset in inventory.datasets}
    assert {"ptbxl", "mimic_iv_ecg", "code15"} <= names

    by_name = {dataset.name: dataset for dataset in inventory.datasets}
    assert by_name["ptbxl"].records == 3
    assert by_name["mimic_iv_ecg"].records == 2
    assert by_name["code15"].records == 3
    assert any(entry.endswith("chapman.zip") for entry in inventory.archives)
    assert "ptbxl" in render_markdown(inventory)


def test_scan_handles_empty_root(tmp_path: Path) -> None:
    inventory = scan(tmp_path)
    assert inventory.datasets == []
    assert "No known dataset layout found" in render_markdown(inventory)


def test_missing_root_raises_file_not_found(tmp_path: Path) -> None:
    import pytest

    from site_signature.doctor import scan

    with pytest.raises(FileNotFoundError):
        scan(tmp_path / "does-not-exist")
