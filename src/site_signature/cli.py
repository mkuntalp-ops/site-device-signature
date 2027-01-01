from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import gates as gates_lib
from .attribution import attribution
from .config import Config
from .doctor import render_markdown as render_inventory
from .doctor import scan as scan_inventory
from .io import mimic as mimic_io
from .io import ptbxl as ptbxl_io
from .io import synthetic as synthetic_io
from .metrics import band_mass, deletion_auc
from .models.base import NumpySoftmaxModel
from .monitor import detection_auroc, drift_score
from .probe import cart_probe, spectral_fingerprint
from .splits import group_disjoint_split
from .variance import decompose, summarise

MONITOR_BANDS: tuple[tuple[float, float], ...] = ((0.5, 4.0), (4.0, 8.0), (8.0, 15.0), (15.0, 40.0))


def _write(payload: dict, out_dir: str | Path, name: str, markdown: str | None = None) -> Path:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if markdown is not None:
        (target / f"{name}.md").write_text(markdown, encoding="utf-8")
    return path


def _macro_auroc(labels: np.ndarray, probs: np.ndarray, classes: list[str]) -> float:
    from sklearn.metrics import roc_auc_score

    present = [name for name in classes if (labels == name).any()]
    if len(present) < 2:
        return float("nan")
    mask = np.isin(labels, present)
    indices = [classes.index(name) for name in present]
    onehot = np.column_stack([(labels[mask] == name).astype(int) for name in present])
    try:
        return float(
            roc_auc_score(onehot, probs[mask][:, indices], average="macro", multi_class="ovr")
        )
    except ValueError:
        return float("nan")


def run_gates(
    config: Config,
    dataset: str,
    data_root: str | Path | None = None,
    out_dir: str | Path = "reports",
    max_gap_hours: float | None = None,
    with_probe: bool = False,
    nrows: int | None = None,
    n_patients: int = 300,
    records_per_patient: int = 4,
    device_strength: float = 0.8,
) -> dict:
    gap = float(max_gap_hours if max_gap_hours is not None else config.data.max_gap_hours)
    probe_result: dict | None = None
    if dataset == "ptbxl":
        root = Path(data_root) if data_root else config.data.ptbxl_root
        if root is None:
            raise SystemExit("PTB-XL root not provided: pass --data-root or set PTBXL_ROOT")
        frame = ptbxl_io.canonical(ptbxl_io.load_metadata(root))
    elif dataset == "mimic":
        root = Path(data_root) if data_root else config.data.mimic_root
        if root is None:
            raise SystemExit("MIMIC-IV-ECG root not provided: pass --data-root or set MIMIC_ECG_ROOT")
        frame = mimic_io.canonical(mimic_io.load_measurements(root, nrows=nrows))
    elif dataset == "synthetic":
        cohort = synthetic_io.make_cohort(
            n_patients=n_patients,
            records_per_patient=records_per_patient,
            fs=config.data.sampling_rate,
            device_strength=device_strength,
            seed=config.seed,
        )
        frame = synthetic_io.canonical(cohort)
        if with_probe:
            features = spectral_fingerprint(np.asarray(cohort["signals"]), cohort["fs"])
            probe_result = cart_probe(
                features,
                np.asarray(cohort["devices"]),
                np.asarray(cohort["patients"]),
                seed=config.seed,
            )
    else:
        raise SystemExit(f"unknown dataset: {dataset}")

    if nrows is not None:
        report = {"partial": {"nrows": int(nrows)}}
    else:
        report = {}
    report.update(
        gates_lib.compute_gates(
            frame,
            max_gap_hours=gap,
            cart_probe_auroc=(probe_result or {}).get("auroc_ovr"),
        )
    )
    report["dataset"] = dataset
    report["decision"] = gates_lib.check_thresholds(report, config.gates)
    if probe_result is not None:
        report["cart_probe"] = probe_result
    markdown = gates_lib.render_markdown(report, f"{dataset} (n={len(frame)})")
    _write(report, out_dir, f"gates_{dataset}", markdown)
    return report


def run_pilot(
    config: Config,
    out_dir: str | Path = "reports",
    n_patients: int = 150,
    records_per_patient: int = 3,
    strengths: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0),
    seed: int | None = None,
) -> dict:
    seed = int(config.seed if seed is None else seed)
    fs = float(config.data.sampling_rate)
    classes = list(config.classes)
    bands = [tuple(band) for band in MONITOR_BANDS]

    reference = synthetic_io.make_cohort(
        n_patients=n_patients,
        records_per_patient=records_per_patient,
        fs=fs,
        device_strength=0.0,
        seed=seed,
    )
    labels = np.asarray(reference["labels"])
    patients = np.asarray(reference["patients"])
    index_of = {name: position for position, name in enumerate(classes)}
    encoded = np.array([index_of[name] for name in labels])
    train_index, test_index = group_disjoint_split(patients, test_fraction=0.25, seed=seed)
    model = NumpySoftmaxModel(n_classes=len(classes), seed=seed).fit(
        np.asarray(reference["signals"])[train_index],
        encoded[train_index],
        epochs=150,
        learning_rate=0.4,
    )

    reference_signals = np.asarray(reference["signals"])[test_index]
    reference_labels = labels[test_index]
    reference_probs = model.predict_proba(reference_signals)
    reference_auroc = _macro_auroc(reference_labels, reference_probs, classes)
    reference_attr = attribution(model, reference_signals, "integrated_gradients", steps=8)
    reference_band = band_mass(reference_attr, fs, bands)

    targets = []
    for strength in strengths:
        cohort = synthetic_io.make_cohort(
            n_patients=n_patients,
            records_per_patient=records_per_patient,
            fs=fs,
            device_strength=float(strength),
            seed=seed + 1 + int(round(float(strength) * 100)),
        )
        target_labels = np.asarray(cohort["labels"])
        probabilities = model.predict_proba(np.asarray(cohort["signals"]))
        auroc = _macro_auroc(target_labels, probabilities, classes)
        attr = attribution(model, np.asarray(cohort["signals"]), "integrated_gradients", steps=8)
        drift = drift_score(
            reference_band,
            band_mass(attr, fs, bands),
            reference_probs,
            probabilities,
        )
        targets.append(
            {
                "device_strength": float(strength),
                "auroc": auroc,
                "delta_auroc": auroc - reference_auroc,
                **drift,
            }
        )

    degraded = np.array([entry["delta_auroc"] <= -0.02 for entry in targets])
    detector_scores = ("attribution_drift_mean", "attribution_drift_max", "entropy_shift", "confidence_shift")
    detection = {
        name: (
            detection_auroc(np.array([entry.get(name, np.nan) for entry in targets]), degraded)
            if degraded.any() and (~degraded).any()
            else float("nan")
        )
        for name in detector_scores
    }

    probe_cohort = synthetic_io.make_cohort(
        n_patients=n_patients,
        records_per_patient=records_per_patient,
        fs=fs,
        device_strength=1.0,
        seed=seed + 7,
    )
    probe_features = spectral_fingerprint(np.asarray(probe_cohort["signals"]), fs)
    probe_result = cart_probe(
        probe_features,
        np.asarray(probe_cohort["devices"]),
        np.asarray(probe_cohort["patients"]),
        seed=seed,
    )

    probe_probs = model.predict_proba(np.asarray(probe_cohort["signals"]))
    decomposition = decompose(
        probe_probs.max(axis=1),
        np.asarray(probe_cohort["devices"]),
        np.asarray(probe_cohort["patients"]),
    )
    per_class = summarise(
        probe_probs,
        np.asarray(probe_cohort["devices"]),
        np.asarray(probe_cohort["patients"]),
        feature_names=[f"p_{name}" for name in classes],
    )

    rng = np.random.default_rng(seed)
    sample = slice(0, min(64, len(reference_signals)))
    faithful = deletion_auc(model, reference_signals[sample], reference_attr[sample], steps=10)
    random_attr = rng.random(reference_attr[sample].shape)
    baseline = deletion_auc(model, reference_signals[sample], random_attr, steps=10)

    payload = {
        "seed": seed,
        "n_patients": n_patients,
        "records_per_patient": records_per_patient,
        "reference_auroc": reference_auroc,
        "targets": targets,
        "degraded_share": float(degraded.mean()),
        "monitor_detection_auroc": detection,
        "cart_probe": probe_result,
        "variance_decomposition": decomposition,
        "variance_per_class": per_class,
        "faithfulness": {
            "integrated_gradients_deletion_auc": float(np.mean(faithful)),
            "random_deletion_auc": float(np.mean(baseline)),
        },
    }
    lookup = {float(entry["device_strength"]): entry for entry in targets}
    markdown_lines = [
        "# Synthetic pilot",
        "",
        f"Reference macro AUROC (patient-disjoint): **{reference_auroc:.3f}**",
        "",
        "| device strength | AUROC | ΔAUROC | attribution drift | entropy shift |",
        "|---:|---:|---:|---:|---:|",
    ]
    for strength in strengths:
        entry = lookup[float(strength)]
        markdown_lines.append(
            f"| {entry['device_strength']:.2f} | {entry['auroc']:.3f} | {entry['delta_auroc']:+.3f} | "
            f"{entry['attribution_drift_mean']:.4f} | {entry.get('entropy_shift', float('nan')):.4f} |"
        )
    markdown_lines += [
        "",
        "| detector | detection AUROC |",
        "|---|---:|",
        *[f"| {name} | {value:.3f} |" for name, value in detection.items()],
        "",
        f"Cart probe AUROC (waveform → device): **{probe_result.get('auroc_ovr', float('nan')):.3f}**",
        f"Cart share of prediction variance: **{decomposition['cart_share']:.3f}**; "
        f"subject share: **{decomposition['subject_share']:.3f}**",
        f"Deletion AUROC (IG) {float(np.mean(faithful)):.3f} vs random {float(np.mean(baseline)):.3f}",
    ]
    _write(payload, out_dir, "pilot", "\n".join(markdown_lines) + "\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="site-signature", description=__doc__)
    parser.add_argument("--config", default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)

    gates_parser = subparsers.add_parser("gates", help="compute go/no-go gate statistics")
    gates_parser.add_argument("--dataset", choices=("ptbxl", "mimic", "synthetic"), required=True)
    gates_parser.add_argument("--data-root", default=None)
    gates_parser.add_argument("--out", default="reports")
    gates_parser.add_argument("--max-gap-hours", type=float, default=None)
    gates_parser.add_argument("--with-probe", action="store_true")
    gates_parser.add_argument("--nrows", type=int, default=None)
    gates_parser.add_argument("--n-patients", type=int, default=300)
    gates_parser.add_argument("--records-per-patient", type=int, default=4)
    gates_parser.add_argument("--device-strength", type=float, default=0.8)

    doctor_parser = subparsers.add_parser("doctor", help="inventory a disk for known ECG datasets")
    doctor_parser.add_argument("--root", required=True)
    doctor_parser.add_argument("--out", default="reports")
    doctor_parser.add_argument("--max-depth", type=int, default=5)
    doctor_parser.add_argument("--name", default="disk")

    pilot_parser = subparsers.add_parser("pilot", help="run the synthetic end-to-end pilot")
    pilot_parser.add_argument("--out", default="reports")
    pilot_parser.add_argument("--n-patients", type=int, default=150)
    pilot_parser.add_argument("--records-per-patient", type=int, default=3)
    pilot_parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(argv)
    config = Config.load(args.config)

    if args.command == "gates":
        report = run_gates(
            config,
            args.dataset,
            data_root=args.data_root,
            out_dir=args.out,
            max_gap_hours=args.max_gap_hours,
            with_probe=args.with_probe,
            nrows=args.nrows,
            n_patients=args.n_patients,
            records_per_patient=args.records_per_patient,
            device_strength=args.device_strength,
        )
        print(gates_lib.render_markdown(report, args.dataset))
        return 0

    if args.command == "doctor":
        try:
            inventory = scan_inventory(args.root, max_depth=args.max_depth)
        except FileNotFoundError:
            raise SystemExit(
                f"path not found: {args.root}\n"
                "check the mount point first, e.g.: ls /media /mnt /run/media; "
                "then pass the device root with --root"
            )
        markdown = render_inventory(inventory)
        _write(
            {
                "root": inventory.root,
                "scanned_directories": inventory.scanned_directories,
                "truncated": inventory.truncated,
                "datasets": [vars(dataset) for dataset in inventory.datasets],
                "archives": inventory.archives,
            },
            args.out,
            f"doctor_{args.name}",
            markdown,
        )
        print(markdown)
        return 0

    if args.command == "pilot":
        payload = run_pilot(
            config,
            out_dir=args.out,
            n_patients=args.n_patients,
            records_per_patient=args.records_per_patient,
            seed=args.seed,
        )
        print(json.dumps({k: v for k, v in payload.items() if k != "targets"}, indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
