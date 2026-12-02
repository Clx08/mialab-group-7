"""Render native-space MRI overlays for the extreme post-CCA 3D Dice scores."""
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
    post = scores[:, :, 1]
    return [(rank, *np.unravel_index(index, post.shape))
            for rank, index in (("best", post.argmax()), ("worst", post.argmin()))]


def overlay_figure(t1, ref, raw, filtered, label, name, subject, rank, dice):
    # LPS coronal planes: x increases right to left, z increases inferior to superior.
    images = [sitk.DICOMOrient(im, "LPS") for im in (t1, ref, raw, filtered)]
    gray, truth, base, post = [sitk.GetArrayViewFromImage(im) for im in images]
    truth = truth == label
    y = int(np.argmax(truth.sum(axis=(0, 2))))
    target = truth[:, y, :]
    if not target.any():
        raise ValueError(f"Missing reference tissue {name} for {subject}.")
    plane = gray[:, y, :]
    masks = [base[:, y, :] == label, post[:, y, :] == label]
    z, x = np.where(target | masks[0] | masks[1])
    spacing = images[0].GetSpacing()
    margin_x, margin_z = [max(1, round(9 / s)) for s in (spacing[0], spacing[2])]
    x0, x1 = max(0, x.min()-margin_x), min(plane.shape[1], x.max()+margin_x+1)
    z0, z1 = max(0, z.min()-margin_z), min(plane.shape[0], z.max()+margin_z+1)
    crop = np.s_[z0:z1, x0:x1]
    lo, hi = np.percentile(plane[plane > 0], [1, 99])
    options = dict(origin="lower", aspect=spacing[2]/spacing[0], interpolation="nearest")
    colors = ["#40c9c1", "#ffad56", "#cb80e8"]
    palette = ListedColormap([(0, 0, 0, 0), *colors])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8))
    fig.subplots_adjust(left=.025, right=.975, top=.77, bottom=.19, wspace=.035)
    fig.text(.03,.932,f"{name}  |  {rank.capitalize()} post-CCA Dice", fontsize=19,
             weight="bold", color="#203849")
    fig.text(.03,.873,f"Subject {subject}   ·   Native coronal MRI   ·   Same slice in all three views",
             fontsize=10, color="#526473")
    titles = ["Reference anatomy", f"Baseline   {dice[0]:.4f}", f"After CCA   {dice[1]:.4f}"]
    for i, ax in enumerate(axes):
        ax.imshow(plane[crop], cmap="gray", vmin=lo, vmax=hi, **options)
        if i == 0:
            ax.contour(target[crop], [.5], colors=colors[:1], linewidths=.9)
        else:
            chosen = masks[i-1][crop]
            gt = target[crop]
            codes = np.select([gt & chosen, chosen & ~gt, gt & ~chosen], [1, 2, 3], default=0)
            ax.imshow(codes, cmap=palette, vmin=0, vmax=3, alpha=.65, **options)
        for xpos, side in [(.04, "R"), (.92, "L")]:
            ax.text(xpos,.035,side,transform=ax.transAxes,color="white",fontsize=9,
                    bbox=dict(facecolor="black",edgecolor="none",alpha=.65,pad=1.5))
        ax.set_title(titles[i], fontsize=11, color="#203849", weight="bold")
        ax.set_axis_off()
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,["Overlap", "Over-segmentation", "Missed tissue"])],
               loc="lower center",bbox_to_anchor=(.5,.076),frameon=False,ncol=3,fontsize=10)
    fig.text(.5,.043,"Scores use the full 3D volumes. The displayed plane has the largest annotated coronal area.",
             ha="center",fontsize=9,color="#526473")
    return fig


def save_examples(subjects, tissues, scores, data, output, raw_dir=None, config=None):
    if set(subjects) != set(RAW_HASHES) or set(tissues) != set(LABELS.values()):
        raise ValueError("MRI examples require the four frozen validation subjects and five tissue classes.")
    names = {name: label for label, name in LABELS.items()}
    atlas = sitk.ReadImage(str(data / "atlas" / "mni_icbm152_t1_tal_nlin_sym_09a.nii.gz"))
    params = ImagePostProcessingParameters.from_json(str(config or REGISTERED_PRESET))
    model = coordinates = None
    volumes = {}
    for rank, i, j in extreme_indices(scores):
        subject = subjects[i]
        folder = data / "train" / subject
        if subject not in volumes:
            transform = sitk.ReadTransform(str(folder / "affine.txt"))
            ref = sitk.ReadImage(str(folder / "labels_native.nii.gz"))
            t1 = sitk.ReadImage(str(folder / "T1native.nii.gz"))
            if any(getattr(ref, prop)() != getattr(t1, prop)()
                   for prop in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection")):
                raise ValueError(f"T1 and annotation grids differ for {subject}.")
            if raw_dir is None:
                if model is None:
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
        name = tissues[j]
        label = names[name]
        truth = sitk.GetArrayViewFromImage(ref) == label
        actual = []
        for im in (raw, filtered):
            mask = sitk.GetArrayViewFromImage(im) == label
            actual.append(2*np.count_nonzero(mask & truth)/(mask.sum()+truth.sum()))
        if not np.allclose(actual, scores[i,j], rtol=0, atol=0.00000051):
            raise ValueError(f"CSV and segmentation Dice disagree for {subject}/{name}. Check --config and --data.")
        readable = {"WhiteMatter": "White matter", "GreyMatter": "Grey matter"}.get(name, name)
        fig = overlay_figure(t1, ref, raw, filtered, label, readable, subject, rank, actual)
        path = output / f"segmentation_{rank}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(path.resolve())
