"""Select one global size cutoff and connectivity per tissue on frozen validation masks."""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from evaluate_registered_cca import LABELS, MODEL_SHA256, RAW_HASHES, ROOT


def component_counts(raw, reference, transform, label, connectivity):
    """Count components in atlas voxels, but measure overlap in native space."""
    components = sitk.ConnectedComponent(raw == label, connectivity == 26)
    sizes = np.bincount(sitk.GetArrayViewFromImage(components).ravel())[1:]
    native = sitk.Resample(components, reference, transform, sitk.sitkNearestNeighbor, 0)
    ids = sitk.GetArrayViewFromImage(native)
    truth = sitk.GetArrayViewFromImage(reference) == label
    predicted = np.bincount(ids.ravel(), minlength=len(sizes) + 1)[1:]
    overlap = np.bincount(ids[truth], minlength=len(sizes) + 1)[1:]
    order = np.argsort(sizes)
    return sizes[order], predicted[order], overlap[order], int(truth.sum())


def score_cutoffs(stats, cutoffs):
    sizes, predicted, overlap, truth_count = stats
    if not truth_count:
        raise ValueError("Expected the reference tissue in each validation subject.")
    # Components smaller than the cutoff disappear; all larger components remain.
    discarded = np.searchsorted(sizes, cutoffs, side="left")
    retained = predicted.sum() - np.r_[0, predicted.cumsum()][discarded]
    tp = overlap.sum() - np.r_[0, overlap.cumsum()][discarded]
    return 2 * tp / (retained + truth_count)


def select_setting(by_connectivity, subjects):
    best_key = None
    for conn, counts in by_connectivity.items():
        # Removing a component of size s changes the mask at cutoff s + 1.
        cutoffs = np.unique(np.concatenate([[0]] + [counts[i][0] + 1 for i in subjects]))
        means = np.mean([score_cutoffs(counts[i], cutoffs) for i in subjects], axis=0)
        idx = int(np.argmax(means))
        cutoff = int(cutoffs[idx])
        key = (float(means[idx]), -cutoff, -conn)
        if best_key is None or key > best_key:
            best_key = key
            best = (conn, cutoff)
    return best


def optimize(raw_dir, data, output):
    settings = {label: {6: [], 26: []} for label in LABELS}
    for subject, expected_hash in RAW_HASHES.items():
        raw = sitk.ReadImage(str(raw_dir / f"{subject}_raw.mha"))
        if sitk.Hash(raw) != expected_hash or not np.allclose(raw.GetSpacing(), [1, 1, 1]):
            raise ValueError(f"Unexpected frozen mask or spacing for {subject}.")
        folder = data / "train" / subject
        ref = sitk.ReadImage(str(folder / "labels_native.nii.gz"))
        transform = sitk.ReadTransform(str(folder / "affine.txt")).GetInverse()
        for label, candidates in settings.items():
            for conn, counts in candidates.items():
                counts.append(component_counts(raw, ref, transform, label, conn))
        print(f"Counted {subject}", flush=True)

    preset = {"schema_version": 2, "status": "exploratory_registered_validation",
              "expected_spacing_mm": [1, 1, 1], "threshold_unit": "voxels", "removal_label": 0,
              "validation_subjects": list(RAW_HASHES), "model_sha256": MODEL_SHA256,
              "selection_rule": "Maximize mean native-space Dice per tissue across validation subjects. "
                                "Tie-break by smaller cutoff, then lower connectivity.",
              "connectivity": {}, "min_size_voxels": {}}
    indices = list(range(len(RAW_HASHES)))
    for label, candidates in settings.items():
        conn, cutoff = select_setting(candidates, indices)
        preset["connectivity"][label] = conn
        preset["min_size_voxels"][label] = cutoff
        fitted = [score_cutoffs(counts, cutoff) for counts in candidates[conn]]
        # Re-select on three subjects and evaluate the omitted subject only.
        held_out = []
        for i in indices:
            k, t = select_setting(candidates, [j for j in indices if j != i])
            held_out.append(score_cutoffs(candidates[k][i], t))
        print(f"{LABELS[label]:12s} connectivity={conn:2d} cutoff={cutoff:6d} "
              f"validation={np.mean(fitted):.6f} leave-one-out={np.mean(held_out):.6f} "
              f"per-subject={np.round(fitted, 6)}")
    output.write_text(json.dumps(preset, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path, help="Atlas-space masks from evaluate_registered_cca.py --output.")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON preset.")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    optimize(args.raw_dir, args.data, args.output)
