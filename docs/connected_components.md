# Label-wise 3-D connected-component filtering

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
- `connectivity`: 6 (faces) or 26 (faces, edges and vertices).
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

`ImagePostProcessingParameters(min_size_voxels=0, connectivity=6)` adapts the
function to the existing pymia filter interface. In `pipeline.py`, an explicit
configuration can be passed to the existing post-processing batch call:

```python
post_process_params = {
    'simple_post': True,
    'min_component_size': 100,
    'component_connectivity': 6,
}
```

Leaving out the new settings preserves the default unfiltered baseline. This
method does not depend on probability images. Other post-processing methods can
remain independent and be compared against exactly the same raw predictions.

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

The experimental preset is stored once in
`configs/connected_components_validation.json`. These settings were measured on
the frozen 100-tree, maximum-depth-20 classifier predictions for validation
subjects `101107`, `111716`, `115320` and `116524`. The classifier used the other
16 subjects from the original training directory. The ten original test subjects
remain unused.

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
filtered = ImagePostProcessing().execute(prediction, params)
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
model. Omitting the option preserves the original unfiltered baseline.
