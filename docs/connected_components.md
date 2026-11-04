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
