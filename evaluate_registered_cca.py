"""Reproduce the registered validation predictions with the frozen project forest."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import SimpleITK as sitk
import sklearn

from mialab.filtering.feature_extraction import AtlasCoordinates
from mialab.filtering.postprocessing import (
    ConnectedComponentPostProcessing, ImagePostProcessingParameters,
)


RAW_HASHES = {
    "101107": "cb941c7d10f785c058e83be755ce8e5e9e4074d6",
    "111716": "f517d170dfee221e456cdb78deae5fda1ed063d8",
    "115320": "a86bfdff69d0bbe98ac14ff05ba5b14a265bad6f",
    "116524": "813d3ca4dafd177044f3a87ea96ef57e6270c54b",
}
MODEL_SHA256 = "be56988b9b102dacc7f3040be63e8acdc7d4d201b75632c1247abfd0a87a01cb"
LABELS = {1: "WhiteMatter", 2: "GreyMatter", 3: "Hippocampus", 4: "Amygdala", 5: "Thalamus"}
ROOT = Path(__file__).resolve().parent
REGISTERED_PRESET = ROOT / "configs" / "connected_components_registered.json"


def native_dice(image, reference, native_to_atlas):
    """Resample discrete predictions onto the annotation grid and score each label."""
    prediction = sitk.Resample(image, reference, native_to_atlas, sitk.sitkNearestNeighbor, 0)
    overlap = sitk.LabelOverlapMeasuresImageFilter()
    overlap.Execute(sitk.Cast(reference, sitk.sitkUInt8), sitk.Cast(prediction, sitk.sitkUInt8))
    return {label: overlap.GetDiceCoefficient(label) for label in LABELS}


def tissue_metrics(prediction, reference):
    """One-vs-rest counts on the entire native grid, including background."""
    pred = sitk.GetArrayViewFromImage(prediction)
    ref = sitk.GetArrayViewFromImage(reference)
    result = {}
    for label in LABELS:
        p, r = pred == label, ref == label
        tp = int(np.count_nonzero(p & r))
        npred, nref = int(p.sum()), int(r.sum())
        fp, fn = npred - tp, nref - tp
        if not nref:
            raise ValueError(f"Reference lacks expected validation label {label}.")
        result[label] = dict(DICE=2*tp/(npred+nref), TP=tp, FP=fp, FN=fn,
                             TN=int(p.size)-tp-fp-fn, PRED_VOXELS=npred, REF_VOXELS=nref,
                             PRECISION=tp/npred if npred else None, RECALL=tp/nref,
                             IOU=tp/(nref+fp))
    return result


def save_native_mask(image, directory, subject, method):
    relative = Path("masks") / f"{subject}_{method}_{sitk.Hash(image)}.mha"
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".mha", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        sitk.WriteImage(image, str(temporary), True)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return relative.as_posix()


def predict(model, atlas, coordinates, folder, transform):
    t1 = sitk.ReadImage(str(folder / "T1native.nii.gz"))
    registered = sitk.Resample(t1, atlas, transform, sitk.sitkLinear, 0, sitk.sitkFloat32)
    gradient = sitk.GradientMagnitude(registered)
    intensities = sitk.GetArrayViewFromImage(registered).ravel()
    gradients = sitk.GetArrayViewFromImage(gradient).ravel()
    labels = np.empty(intensities.size, dtype=np.uint8)
    for start in range(0, labels.size, 250000):
        batch = slice(start, start + 250000)
        features = np.column_stack((coordinates[batch], intensities[batch], gradients[batch]))
        labels[batch] = model.predict(features)
    raw = sitk.GetImageFromArray(labels.reshape(atlas.GetSize()[::-1]))
    raw.CopyInformation(atlas)
    return raw


def load_frozen_model(model_path):
    if sha256(model_path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("The model file does not match the frozen validation forest.")
    if sklearn.__version__ != "1.5.2":
        raise RuntimeError("The frozen forest requires scikit-learn==1.5.2.")
    return joblib.load(model_path)


def evaluate(model_path, data, output, csv_path=None, preset=REGISTERED_PRESET, reuse_raw=None):
    atlas = sitk.ReadImage(str(data / "atlas" / "mni_icbm152_t1_tal_nlin_sym_09a.nii.gz"))
    if reuse_raw is None:
        model = load_frozen_model(model_path)
        coordinates = sitk.GetArrayFromImage(AtlasCoordinates().execute(atlas)).reshape(-1, 3).astype(np.float32)
    params = ImagePostProcessingParameters.from_json(str(preset))
    cca = ConnectedComponentPostProcessing()
    results = []
    rows = []
    for subject, expected in RAW_HASHES.items():
        folder = data / "train" / subject
        transform = sitk.ReadTransform(str(folder / "affine.txt"))
        if reuse_raw is None:
            print(f"Predicting {subject}...", flush=True)
            raw = predict(model, atlas, coordinates, folder, transform)
        else:
            print(f"Reading saved prediction for {subject}...", flush=True)
            raw = sitk.ReadImage(str(reuse_raw / f"{subject}_raw.mha"))
            if any(getattr(raw, prop)() != getattr(atlas, prop)()
                   for prop in ("GetSize", "GetDirection", "GetSpacing", "GetOrigin")):
                raise ValueError(f"Saved mask for {subject} is not in the atlas grid.")
        if sitk.Hash(raw) != expected:
            raise ValueError(f"{subject}: raw prediction differs from the reference run.")
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(raw, str(output / f"{subject}_raw.mha"), True)
        filtered = cca.execute(raw, params)
        reference = sitk.ReadImage(str(folder / "labels_native.nii.gz"))
        paired = []
        voxel_mm3 = float(np.prod(reference.GetSpacing()))
        for method, image in (("baseline", raw), ("CCA", filtered)):
            native = sitk.Resample(image, reference, transform.GetInverse(), sitk.sitkNearestNeighbor, 0)
            metrics = tissue_metrics(native, reference)
            scores = {label: values["DICE"] for label, values in metrics.items()}
            paired.append(scores)
            if csv_path is None:
                continue
            mask = save_native_mask(native, csv_path.parent, subject, method)
            for label, name in LABELS.items():
                values = metrics[label]
                post = method == "CCA"
                conn = params.connectivity
                sizes = params.min_size_voxels
                rows.append(dict(SUBJECT=subject+"-PP" if post else subject, LABEL=name,
                                 **values, SUBJECT_ID=subject, METHOD=method, LABEL_ID=label,
                                 DELTA_DICE=scores[label]-paired[0][label], MACRO_DICE=mean(scores.values()),
                                 PRED_MM3=values["PRED_VOXELS"]*voxel_mm3,
                                 REF_MM3=values["REF_VOXELS"]*voxel_mm3, VOXEL_MM3=voxel_mm3,
                                 CONNECTIVITY=(conn.get(label,6) if isinstance(conn,dict) else conn) if post else None,
                                 MIN_VOXELS=(sizes.get(label,0) if isinstance(sizes,dict) else sizes) if post else None,
                                 SPACE="native", MODEL_SHA256=MODEL_SHA256, MASK_PATH=mask))
        before, after = paired
        results.append((before, after))
        for label, name in LABELS.items():
            print(f"{subject:>8}  {name:<12}  {before[label]:.6f}  {after[label]:.6f}")
    print()
    for label, name in LABELS.items():
        before = mean(raw[label] for raw, _ in results)
        after = mean(filtered[label] for _, filtered in results)
        print(f"{'MEAN':>8}  {name:<12}  {before:.6f}  {after:.6f}")
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=csv_path.parent, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(csv_path)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Scores saved to {csv_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to the frozen forest.joblib.")
    parser.add_argument("--reuse-raw", type=Path, help="Use verified saved atlas-space raw masks instead of running prediction.")
    parser.add_argument("--config", type=Path, default=REGISTERED_PRESET,
                        help="CCA preset (default: maximum mean Dice on registered validation subjects).")
    parser.add_argument("--csv", type=Path, default=ROOT / "mia-result" / "registered-validation" / "results.csv",
                        help="Full-precision scores for plot_results.py (default: mia-result/registered-validation/results.csv).")
    parser.add_argument("--output", type=Path, help="Optionally save the verified raw masks in atlas space.")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data",
                        help="Course data directory containing train/ (default: ../data).")
    args = parser.parse_args()
    print(" Subject  Structure          Raw       CCA")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    evaluate(args.model, args.data, args.output, args.csv, args.config, args.reuse_raw)
