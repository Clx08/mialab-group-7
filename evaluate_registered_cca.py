"""Reproduce the registered validation predictions with the frozen project forest."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean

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


def evaluate(model_path, data, output, csv_path=None, preset=REGISTERED_PRESET):
    model = load_frozen_model(model_path)
    atlas = sitk.ReadImage(str(data / "atlas" / "mni_icbm152_t1_tal_nlin_sym_09a.nii.gz"))
    coordinates = sitk.GetArrayFromImage(AtlasCoordinates().execute(atlas)).reshape(-1, 3).astype(np.float32)
    params = ImagePostProcessingParameters.from_json(str(preset))
    cca = ConnectedComponentPostProcessing()
    results = []
    for subject, expected in RAW_HASHES.items():
        folder = data / "train" / subject
        transform = sitk.ReadTransform(str(folder / "affine.txt"))
        print(f"Predicting {subject}...", flush=True)
        raw = predict(model, atlas, coordinates, folder, transform)
        if sitk.Hash(raw) != expected:
            raise ValueError(f"{subject}: raw prediction differs from the reference run.")
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(raw, str(output / f"{subject}_raw.mha"), True)
        filtered = cca.execute(raw, params)
        reference = sitk.ReadImage(str(folder / "labels_native.nii.gz"))
        before = native_dice(raw, reference, transform.GetInverse())
        after = native_dice(filtered, reference, transform.GetInverse())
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
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter=";", lineterminator="\n")
            writer.writerow(("SUBJECT", "LABEL", "DICE"))
            for subject, (before, after) in zip(RAW_HASHES, results):
                for label, name in LABELS.items():
                    writer.writerow((subject, name, before[label]))
                    writer.writerow((subject + "-PP", name, after[label]))
        print(f"Scores saved to {csv_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to the frozen forest.joblib.")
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
    evaluate(args.model, args.data, args.output, args.csv, args.config)
