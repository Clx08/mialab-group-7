# Label-wise 3-D connected-component filtering

## Frozen registered model (four validation subjects)

### Reuse the measurements and segmentations

The normal evaluation writes `mia-result/registered-validation/results.csv` and a
neighbouring `masks/` directory with the native baseline and CCA segmentations.
Keep both together when moving results. Each of the 40 rows represents one
subject, tissue and method. `SUBJECT_ID` is stable across methods; `SUBJECT`
retains the course's legacy `-PP` suffix. The delimiter is a semicolon.

The CSV includes Dice, precision, recall, IoU, one-vs-rest voxel counts (TP,
FP, FN, TN), predicted and reference volumes in voxels and mm³, change from
baseline, the subject's unweighted five-tissue mean, CCA settings, model
checksum and the relative native-mask path. Macro Dice is repeated across
the five tissues of a subject/method. A blank precision means that no voxels
were predicted. The CCA size cutoff is measured in atlas voxels.

```python
import pandas as pd

results = pd.read_csv("mia-result/registered-validation/results.csv", sep=";",
                      dtype={"SUBJECT_ID": str})
print(results.pivot_table(index="LABEL", columns="METHOD", values="DICE", aggfunc="mean"))
```

`python plot_results.py` reads the CSV alone. Add `--segmentations --data ../data`
to read the saved masks and the native T1 and reference images for overlays.
Older three-column CSV files still support Dice plots. To enrich an old run,
use `--reuse-raw PATH` in the evaluation command if the saved atlas predictions
are available.

`evaluate_registered_cca.py` uses `configs/connected_components_registered.json`.
For each tissue, the selection criterion is the unweighted mean of the four
subject-level Dice scores in native space. Filtering runs in atlas space and
voxels removed by the filter become background. The search compares 6 and 26
neighbors and every whole-voxel size cutoff that changes a predicted mask.
Every subject receives the same settings for a given tissue. The original
course adapter and its earlier preset are still available for comparison.

| Tissue | Neighbors | Minimum voxels | Raw Dice | Earlier CCA | Selected CCA |
|---|---:|---:|---:|---:|---:|
| White matter | 6 | 4,225 | 0.768892 | 0.794358 | 0.794358 |
| Grey matter | 6 | 61,535 | 0.605708 | 0.619961 | 0.632044 |
| Hippocampus | 6 | 223 | 0.489832 | 0.493115 | 0.506359 |
| Amygdala | 6 | 33 | 0.493012 | 0.493012 | 0.503694 |
| Thalamus | 6 | 352 | 0.738891 | 0.745611 | 0.749513 |

These are selection-set scores. Repeating selection on three subjects and
scoring the fourth gives an exploratory mean amygdala Dice of 0.503225.
Independent test subjects were reserved. In native space the selected filter
removed 789 false-positive amygdala voxels and one true-positive voxel across
the four validation subjects.

To reproduce the search using saved atlas-space masks from
`evaluate_registered_cca.py --output masques_bruts`, run:

```bash
python optimize_registered_cca.py masques_bruts --data ../data --output my_registered_preset.json
```

Run the normal evaluation and plot commands to use the selected preset.
To reproduce the earlier four-subject comparison, supply
`--config configs/connected_components_validation.json` and a separate
`--csv` path to the evaluation command.

This module implements Clement's post-processing method. It removes small
disconnected regions from a predicted segmentation. It does not use ground truth,
train a classifier, fill holes or select just one largest region per tissue.

## Contract

- Input: a scalar, 3-D SimpleITK image with integer pixels.
- Class IDs: 0 background, 1 white matter, 2 grey matter, 3 hippocampus,
  4 amygdala, 5 thalamus.
- `min_size_voxels`: a non-negative integer, or a mapping from class ID 1–5
  to a non-negative integer. Unspecified classes are left unchanged.
- A component is removed only when its voxel count is strictly below its
  class threshold. A component exactly at the threshold survives.
- `connectivity`: 6 (faces), 26 (faces, edges and vertices), or a mapping
  from tissue label to 6 or 26. Unspecified tissues in a mapping use 6.
- Removed voxels become background (0). This can create internal background
  regions; no replacement tissue is inferred.
- Output: a new image with unchanged anatomical IDs, pixel type, size, spacing,
  origin and direction. The input is not modified.
- Thresholds 0 and 1 are identity settings. The default is 0 to preserve the
  original unfiltered reference until an experiment explicitly enables filtering.

The input remains an image rather than an array. SimpleITK handles the complete
3-D neighborhood; callers do not need to reorder NumPy axes.

## Direct use

```python
from mialab.filtering.connected_components import filter_small_components

filtered = filter_small_components(prediction, min_size_voxels=100, connectivity=6)
per_class = filter_small_components(prediction, min_size_voxels={1: 100, 3: 10})
```

These numbers are illustrative. Select thresholds on validation data and retain
the untouched test split for final evaluation. Record the subjects, baseline
prediction files, connectivity, threshold units, and reassignment policy.

## Pipeline integration

`ImagePostProcessingParameters(min_size_voxels=0, connectivity=6, expected_spacing_mm=None)` adapts the
function to the existing pymia filter interface through ConnectedComponentPostProcessing. In `pipeline.py`, an explicit
configuration can be passed to the existing post-processing batch call:

```python
post_process_params = {
    'simple_post': True,
    'min_component_size': 100,
    'component_connectivity': 6,
}
```

With simple_post enabled and no component settings, the pipeline applies
morphological opening. To produce an unfiltered prediction through the
post-processing adapter, leave simple_post and crf_post disabled. The CLI
writes the raw prediction and its scores in either mode. Component filtering
uses the same label image and does not require probability images.

## Tests

From the repository root, with the project dependencies installed:

```powershell
python -m unittest discover -s test -p test_connected_components.py -v
```

The tests cover bilateral regions, separate anatomical labels that touch each
other, size boundaries, diagonal contacts, class-specific thresholds, unchanged
inputs and geometry, repeated application, empty images, invalid inputs and the
existing pipeline adapter. No patient data is required for these checks.

## Decision record: structure-specific settings, 4 November 2026

The table below records the initial experimental preset; the current preset at
`configs/connected_components_validation.json` is described in the update below.
These settings were measured on
the frozen 100-tree, maximum-depth-20 classifier predictions for validation
subjects `101107`, `111716`, `115320` and `116524`. The classifier used the other
16 subjects from the original training directory. The connected-component
experiment reserved the ten original test subjects. The earlier morphology run
on the shared branch evaluated those ten subjects.

A single global threshold of 6280 gave the best mean Dice on the earlier
ten-voxel grid, but two patient/tissue pairs became worse. A correctly predicted
small anatomical structure can also be smaller than that shared cutoff. We
therefore select thresholds independently for each class, requiring that none
of the four observed patient Dice values decreases relative to no filtering.
Among admissible settings, maximize the four-patient class mean, breaking ties
in favor of the smallest threshold. Include 0 as an identity fallback.

| Label | Structure | Minimum size (voxels) | Reason |
| ---: | --- | ---: | --- |
| 1 | White matter | 8940 | Best admissible class mean; all four validation subjects improve. |
| 2 | Grey matter | 10840 | Best admissible class mean; all four validation subjects improve. |
| 3 | Hippocampus | 0 | Mean-only selection would use 160, but it degrades subject 116524. Preserve this class. |
| 4 | Amygdala | 0 | Mean-only selection would use 40, but it degrades subject 116524. Preserve this class. |
| 5 | Thalamus | 60 | Smallest admissible cutoff attaining the best class mean; all four subjects improve. |

The combined preset changes macro Dice from 0.476210 to 0.490880: 12 patient/tissue
pairs improve, eight are unchanged, and none declines on these four patients.
The former global 6280 setting reached 0.491849 but degraded two pairs. This
decision favors observed patient-wise preservation over the highest global mean.
Zero does not mean a class never needs processing; it disables this size filter
because no positive candidate met the chosen benefit-and-preservation rule.

This rule was motivated by earlier results on the same validation set. It does
not guarantee preservation of every anatomical detail or of future patients.
The preset is exploratory and must be coordinated with Ariana before adoption
as the group's common reference. Its scores do not validate it for a different
classifier or preprocessing pipeline.

Load it explicitly through the pymia adapter:

```python
params = ImagePostProcessingParameters.from_json('configs/connected_components_validation.json')
filtered = ConnectedComponentPostProcessing().execute(prediction, params)
```

Or pass `component_config='configs/connected_components_validation.json'` with
`simple_post=True` to the existing `post_process`/`post_process_batch` functions.
It cannot be combined with `min_component_size` or `component_connectivity`.
The course entry point also accepts:

```powershell
python pipeline.py --postprocess_config configs/connected_components_validation.json
```

This explicitly applies the preset to whatever classifier that invocation
trains; it does not change the classifier's settings. The course default is still
one shallow tree, whereas the reported validation used the frozen 100-tree
model. Without the option, the CLI uses morphological opening. The raw
prediction is saved separately in both cases.

## Decision update: class-specific connectivity, 10 November 2026

The previous conservative preset is the comparator. Before scoring the new
candidates, the experiment declared that a change must increase class-mean Dice
and must not decrease any of the four patients' Dice relative to that previous
preset (tolerance `1e-12`). The search compares 26-connectivity on the same
ten-voxel threshold grid, with the previous class setting as fallback. It does
not retune the classifier, reuse training predictions for scoring, or access the
ten original test patients.

With 6-connectivity, voxels that meet only at an edge or corner belong to
separate groups. Using 26-connectivity can keep such a group together before
applying its size cutoff. This is a candidate definition of connectivity, not
proof of anatomical correctness. At the old cutoffs, 26-connectivity for all
tissues reduces mean Dice from `0.490880` to `0.482357` and worsens 12 of 20
patient/tissue pairs. That shared change is rejected.

Only the hippocampus has a strictly better admissible 26-connectivity setting:

| Structure | Minimum size (voxels) | Connectivity | Previous mean Dice | Current mean Dice |
| --- | ---: | ---: | ---: | ---: |
| White matter | 8940 | 6 | 0.797856 | 0.797856 |
| Grey matter | 10840 | 6 | 0.587070 | 0.587070 |
| Hippocampus | 30 | 26 | 0.283449 | 0.286951 |
| Amygdala | 0 (disabled) | 6 | 0.230954 | 0.230954 |
| Thalamus | 60 | 6 | 0.555072 | 0.555072 |

Overall macro Dice increases from `0.4908802735` to `0.4915805383`.
Relative to the previous preset, four patient/tissue scores improve, sixteen
are unchanged, and none decreases. Hippocampus Dice improves by at least
`0.0009863455` per patient. Other tissues are voxel-for-voxel identical to the
previous filtered outputs. Relative to the unfiltered classifier, the current
preset improves sixteen pairs and leaves four unchanged.

Post-selection error accounting shows that the new hippocampus cleanup removes
2027 voxels across the four patients: 1985 false positives and 42 true positives
(0, 0, 21 and 21 correct voxels removed in subject order 101107, 111716, 115320,
116524). Better Dice does not mean preservation of every correct anatomical
detail. The four reused validation cases do not establish performance on new
patients, and repeated parameter selection can overfit them. Keep the current
settings fixed before any independent final evaluation.

### Calibrated spacing and compatibility

The current preset uses schema version 2 and explicitly records
`expected_spacing_mm: [1.0, 1.0, 1.0]`. The adapter checks every spacing axis
against that value with absolute tolerance `1e-6` and zero relative tolerance.
It rejects incompatible resolution before filtering, including a voxel with the
same volume but different axis spacing. It does not resample the image or
silently scale the thresholds. This is an application guard, not validation on
other resolutions or classifiers.

Schema 2 requires the spacing field and allows an explicit five-tissue
connectivity mapping. An older loader rejects schema 2 instead of silently
ignoring these requirements. Schema-1 scalar-connectivity presets remain
supported. The direct `filter_small_components` function still uses voxel
thresholds without imposing a calibrated spacing; callers of that low-level
API are responsible for choosing suitable parameters.

```python
params = ImagePostProcessingParameters.from_json('configs/connected_components_validation.json')
filtered = ConnectedComponentPostProcessing().execute(prediction, params)

# Direct use, with explicit caller-selected voxel thresholds:
filtered = filter_small_components(prediction, {1: 8940, 2: 10840, 3: 30, 5: 60},
                                   connectivity={3: 26})
```

Zero thresholds leave the prediction unchanged. Validation uses the saved 100-tree,
maximum-depth-20 classifier predictions; loading these settings into the course
pipeline does not make them validated for its different default classifier.
