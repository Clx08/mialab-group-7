"""Render native-space MRI overlays for the extreme subject-level macro Dice scores."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import SimpleITK as sitk

from evaluate_registered_cca import (LABELS, RAW_HASHES, REGISTERED_PRESET, ROOT,
                                     load_frozen_model, predict)
from mialab.filtering.feature_extraction import AtlasCoordinates
from mialab.filtering.postprocessing import ConnectedComponentPostProcessing, ImagePostProcessingParameters


def extreme_indices(scores):
    """Rank subjects by post-CCA 3D macro Dice (each foreground tissue counts once)."""
    means = scores[:, :, 1].mean(axis=1)
    return [("best", int(means.argmax())), ("worst", int(means.argmin()))]


TISSUE_STYLE = {
    1: ("White matter", "#88b8ff"),
    2: ("Grey matter", "#ed987b"),
    3: ("Hippocampus", "#f7db5f"),
    4: ("Amygdala", "#ef8fcd"),
    5: ("Thalamus", "#45c7ad"),
}


def representative_planes(truth, count=2):
    """Prefer many visible reference tissues and balance small and large structures."""
    areas = np.array([(truth == label).sum(axis=(0, 2)) for label in TISSUE_STYLE])
    peaks = areas.max(axis=1, keepdims=True)
    fractions = areas / np.maximum(peaks, 1)
    # Rank distinct coronal sections by coverage, then fractional reference area.
    quality = (areas > 0).sum(axis=0) + .9 * fractions.mean(axis=0)
    chosen = []
    for _ in range(count):
        y = int(quality.argmax())
        if quality[y] <= 0:
            break
        chosen.append(y)
        quality[max(0, y-5):y+6] = -1
    return sorted(chosen)


def overlay_figure(t1, ref, raw, filtered, subject, rank, means):
    images = [sitk.DICOMOrient(im, "LPS") for im in (t1, ref, raw, filtered)]
    gray, truth, base, post = [sitk.GetArrayViewFromImage(im) for im in images]
    planes = representative_planes(truth)
    if not planes:
        raise ValueError("No foreground in the subject's annotation.")
    spacing = images[0].GetSpacing()
    opts = dict(origin="lower", aspect=spacing[2]/spacing[0], interpolation="nearest")
    palette = ListedColormap([(0, 0, 0, 0)] + [c for _, c in TISSUE_STYLE.values()])
    fig, axes = plt.subplots(len(planes), 3, figsize=(10.4, 1.9+2.9*len(planes)), squeeze=False)
    fig.subplots_adjust(left=.06, right=.985, bottom=.15, top=.84, wspace=.028, hspace=.06)
    fig.text(.06,.949,f"{rank.capitalize()} global Dice   ·   Subject {subject}",
             fontsize=20, weight="bold", color="#203849")
    fig.text(.06,.903,"All five tissues   /   Registered validation   /   Native coronal MRI",
             fontsize=11, color="#526473")
    titles = ["Reference", f"Baseline   {means[0]:.4f}", f"After CCA   {means[1]:.4f}"]
    for col, title in enumerate(titles):
        axes[0,col].set_title(title, fontsize=12, weight="bold", color="#203849", pad=6)
    foreground = np.any(np.stack([v[:,planes,:] != 0 for v in (truth,base,post)]), axis=(0,2))
    z, x = np.where(foreground)
    crop = np.s_[max(0,z.min()-7):z.max()+8, max(0,x.min()-7):x.max()+8]
    for row, y in enumerate(planes):
        plane = gray[:,y,:]
        lo, hi = np.percentile(plane[plane>0], [1,99])
        for col, labels in enumerate((truth,base,post)):
            ax = axes[row,col]
            ax.imshow(plane[crop], cmap="gray", vmin=lo, vmax=hi, **opts)
            ax.imshow(labels[:,y,:][crop], cmap=palette, vmin=-.5, vmax=5.5, alpha=.72, **opts)
            for pos, side in [(.035,"R"),(.92,"L")]:
                ax.text(pos,.035,side,transform=ax.transAxes,color="white",fontsize=8,
                        bbox=dict(facecolor="black",edgecolor="none",alpha=.7,pad=1))
            if col == 0:
                ax.text(.035,.92,f"y = {y}",transform=ax.transAxes,color="white",fontsize=8,
                        bbox=dict(facecolor="black",edgecolor="none",alpha=.7,pad=1.5))
            ax.set_axis_off()
    handles = [Patch(color=c,label=name) for name,c in TISSUE_STYLE.values()]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.065),ncol=5,frameon=False,fontsize=10)
    fig.text(.52,.043,"Global Dice is the mean of the five full-volume tissue scores. Slices are selected from the reference.",
             ha="center",fontsize=9,color="#526473")
    return fig


def read_mask_paths(csv_path):
    if csv_path is None:
        return {}
    paths = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if "MASK_PATH" not in (reader.fieldnames or []):
            return {}
        for row in reader:
            key = row["SUBJECT_ID"], row["METHOD"]
            relative = Path(row["MASK_PATH"])
            if row["SPACE"] != "native" or relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Expected a relative native mask path in the CSV.")
            path = csv_path.parent / relative
            if key in paths and paths[key] != path:
                raise ValueError(f"Conflicting masks for {key}.")
            paths[key] = path
    return paths


def save_examples(subjects, tissues, scores, data, output, raw_dir=None, config=None, csv_path=None):
    if set(subjects) != set(RAW_HASHES) or set(tissues) != set(LABELS.values()):
        raise ValueError("MRI examples require the four frozen validation subjects and five tissue classes.")
    names = {name: label for label, name in LABELS.items()}
    cached = read_mask_paths(csv_path) if raw_dir is None and config is None else {}
    model = coordinates = None
    volumes = {}
    for rank, i in extreme_indices(scores):
        subject = subjects[i]
        folder = data / "train" / subject
        if subject not in volumes:

            ref = sitk.ReadImage(str(folder / "labels_native.nii.gz"))
            t1 = sitk.ReadImage(str(folder / "T1native.nii.gz"))
            if any(getattr(ref, prop)() != getattr(t1, prop)()
                   for prop in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection")):
                raise ValueError(f"T1 and annotation grids differ for {subject}.")
            if cached:
                native = [sitk.ReadImage(str(cached[subject, method])) for method in ("baseline", "CCA")]
                for image in native:
                    if any(getattr(ref, prop)() != getattr(image, prop)()
                           for prop in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection")):
                        raise ValueError(f"Saved segmentation grid differs from the annotation for {subject}.")
            else:
                transform = sitk.ReadTransform(str(folder / "affine.txt"))
                params = ImagePostProcessingParameters.from_json(str(config or REGISTERED_PRESET))
                if raw_dir is None:
                    if model is None:
                        atlas = sitk.ReadImage(str(data / "atlas" / "mni_icbm152_t1_tal_nlin_sym_09a.nii.gz"))
                        model = load_frozen_model(ROOT / "models" / "forest.joblib")
                        coords = AtlasCoordinates().execute(atlas)
                        coordinates = sitk.GetArrayFromImage(coords).reshape(-1,3).astype(np.float32)
                    raw = predict(model, atlas, coordinates, folder, transform)
                else:
                    raw = sitk.ReadImage(str(raw_dir / f"{subject}_raw.mha"))
                if sitk.Hash(raw) != RAW_HASHES[subject]:
                    raise ValueError(f"Unexpected baseline mask for {subject}.")
                filtered = ConnectedComponentPostProcessing().execute(raw, params)
                native = [sitk.Resample(im, ref, transform.GetInverse(), sitk.sitkNearestNeighbor, 0)
                          for im in (raw, filtered)]
            volumes[subject] = (t1, ref, *native)
        t1, ref, raw, filtered = volumes[subject]
        actual = np.empty((len(tissues), 2))
        reference = sitk.GetArrayViewFromImage(ref)
        for j, name in enumerate(tissues):
            label = names[name]
            truth = reference == label
            for k, im in enumerate((raw, filtered)):
                mask = sitk.GetArrayViewFromImage(im) == label
                actual[j,k] = 2*np.count_nonzero(mask & truth)/(mask.sum()+truth.sum())
        if not np.allclose(actual, scores[i], rtol=0, atol=.00000051):
            raise ValueError(f"CSV and segmentation Dice disagree for {subject}. Check --config and --data.")
        fig = overlay_figure(t1, ref, raw, filtered, subject, rank, actual.mean(axis=0))
        path = output / f"segmentation_{rank}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(path.resolve())
