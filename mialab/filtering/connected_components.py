"""Remove small, class-specific connected components from a 3-D prediction."""
from collections.abc import Mapping
from numbers import Integral
from typing import Dict, Union

import numpy as np
import SimpleITK as sitk


TISSUE_LABELS = (1, 2, 3, 4, 5)
SCALAR_INTEGER_PIXEL_IDS = (
    sitk.sitkInt8, sitk.sitkUInt8, sitk.sitkInt16, sitk.sitkUInt16,
    sitk.sitkInt32, sitk.sitkUInt32, sitk.sitkInt64, sitk.sitkUInt64,
)
SizeThreshold = Union[int, Mapping[int, int]]
Connectivity = Union[int, Mapping[int, int]]


def _non_negative_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError('{} must be an integer, not a boolean.'.format(name))
    if value < 0:
        raise ValueError('{} must be non-negative.'.format(name))
    return int(value)


def _thresholds(min_size_voxels: SizeThreshold) -> Dict[int, int]:
    if isinstance(min_size_voxels, Mapping):
        thresholds = {label: 0 for label in TISSUE_LABELS}
        for label, value in min_size_voxels.items():
            if isinstance(label, bool) or not isinstance(label, Integral):
                raise TypeError('Threshold keys must be integer tissue labels 1 to 5.')
            if label not in TISSUE_LABELS:
                raise ValueError('Threshold keys must be tissue labels 1 to 5.')
            thresholds[int(label)] = _non_negative_integer(value, 'Minimum component size')
        return thresholds
    threshold = _non_negative_integer(min_size_voxels, 'Minimum component size')
    return {label: threshold for label in TISSUE_LABELS}


def _connectivities(connectivity: Connectivity) -> Dict[int, int]:
    values = {label: 6 for label in TISSUE_LABELS}
    if isinstance(connectivity, Mapping):
        requested = connectivity.items()
    else:
        requested = ((label, connectivity) for label in TISSUE_LABELS)
    for label, value in requested:
        if isinstance(label, bool) or not isinstance(label, Integral):
            raise TypeError('Connectivity keys must be integer tissue labels 1 to 5.')
        if label not in TISSUE_LABELS:
            raise ValueError('Connectivity keys must be tissue labels 1 to 5.')
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError('connectivity must be the integer 6 or 26 for each tissue.')
        if value not in (6, 26):
            raise ValueError('Supported 3-D connectivities are 6 and 26.')
        values[int(label)] = int(value)
    return values


def filter_small_components(image: sitk.Image, min_size_voxels: SizeThreshold = 0,
                            connectivity: Connectivity = 6) -> sitk.Image:
    """Filter a predicted multiclass segmentation, without using ground truth.

    Each tissue label is processed independently. Components strictly smaller
    than the requested voxel count become background (0). All other voxels
    retain their anatomical labels. Both hemispheres and any other sufficiently
    large disconnected regions may survive; this is not a largest-object filter.

    Args:
        image: A scalar, three-dimensional integer label image. Allowed labels
            are 0 (background), 1 (white matter), 2 (grey matter), 3 (hippocampus),
            4 (amygdala), and 5 (thalamus).
        min_size_voxels: One non-negative integer for all tissues, or a mapping
            from tissue label to minimum size. Unspecified labels are unchanged.
            A threshold of 0 or 1 preserves every component. Units are voxels.
        connectivity: 6 for face connectivity, or 26 for face/edge/vertex
            connectivity. May also map tissue labels to 6 or 26; unspecified
            tissues use 6. All operations use the complete 3-D volume.

    Returns:
        A new image with the same pixel type, size, spacing, origin and direction.
        The input image is not modified.

    Raises:
        TypeError: If the input pixel type or parameter types are unsupported.
        ValueError: If dimensions, labels, connectivity or sizes are invalid.
    """
    if not isinstance(image, sitk.Image):
        raise TypeError('image must be a SimpleITK image.')
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('image must be a scalar three-dimensional label image.')
    if image.GetPixelID() not in SCALAR_INTEGER_PIXEL_IDS:
        raise TypeError('The predicted image must use a scalar integer pixel type.')
    values = sitk.GetArrayViewFromImage(image)
    if values.dtype.kind not in 'iu':
        raise TypeError('The predicted label image must use an integer pixel type.')
    if not np.all(np.isin(np.unique(values), (0,) + TISSUE_LABELS)):
        raise ValueError('The predicted image contains labels outside 0 to 5.')
    connectivities = _connectivities(connectivity)
    thresholds = _thresholds(min_size_voxels)

    output = sitk.Image(image)
    for label in TISSUE_LABELS:
        threshold = thresholds[label]
        if threshold <= 1:
            continue
        binary = image == label
        component_filter = sitk.ConnectedComponentImageFilter()
        component_filter.SetFullyConnected(connectivities[label] == 26)
        components = component_filter.Execute(binary)
        size_filter = sitk.RelabelComponentImageFilter()
        size_filter.SetMinimumObjectSize(min(threshold, image.GetNumberOfPixels() + 1))
        retained = size_filter.Execute(components)
        removed = sitk.And(binary, retained == 0)
        output = sitk.Mask(output, removed == 0)
    return output
