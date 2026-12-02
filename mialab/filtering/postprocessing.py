"""The post-processing module contains classes for image filtering mostly applied after a classification.

Image post-processing aims to alter images such that they depict a desired representation.
"""
import json
import math
import warnings
from numbers import Real
from pathlib import Path

import numpy as np
import pymia.filtering.filter as pymia_fltr
import scipy.ndimage as ndimage
import SimpleITK as sitk

from mialab.filtering.connected_components import Connectivity, filter_small_components
from mialab.filtering.morphology import morphology_image

try:
    import pydensecrf.densecrf as crf
    import pydensecrf.utils as crf_util
except ImportError:
    crf = None


def simple_crf(probability, sigma=1.0, compat=2.0, iterations=5):
    """Simplified CRF (spatial Gaussian kernel only), used if pydensecrf is not installed."""
    unary = -np.log(np.clip(probability, 1e-5, 1.0))
    q = probability
    for _ in range(iterations):
        messages = np.stack([ndimage.gaussian_filter(q_label, sigma) for q_label in q])
        energy = unary + compat * (1 - messages)
        q = np.exp(-(energy - energy.min(axis=0)))
        q /= q.sum(axis=0)
    return q

class ImagePostProcessing(pymia_fltr.Filter):
    """Represents a post-processing filter."""

    def __init__(self):
        """Initializes a new instance of the ImagePostProcessing class."""
        super().__init__()

    def execute(self, image: sitk.Image, params: pymia_fltr.FilterParams = None) -> sitk.Image:
        """Registers an image.

        Args:
            image (sitk.Image): The image.
            params (FilterParams): The parameters.

        Returns:
            sitk.Image: The post-processed image.
        """

        processed_image = image

        for label in [1, 2, 3, 4, 5]: 
            processed_image = morphology_image(processed_image, label=label, background_label=0, operation='opening')

        return processed_image

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'ImagePostProcessing:\n' \
            .format(self=self)


def _expected_spacing(value):
    """Validate an optional preset resolution without changing voxel thresholds."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('expected_spacing_mm must contain three positive finite numbers.')
    if any(isinstance(item, bool) or not isinstance(item, Real)
           or not math.isfinite(item) or item <= 0 for item in value):
        raise ValueError('expected_spacing_mm must contain three positive finite numbers.')
    return tuple(float(item) for item in value)


class ImagePostProcessingParameters(pymia_fltr.FilterParams):
    """Connected-component filtering parameters; zero preserves the baseline."""

    def __init__(self, min_size_voxels=0, connectivity: Connectivity = 6, expected_spacing_mm=None):
        self.min_size_voxels = min_size_voxels
        self.connectivity = connectivity
        self.expected_spacing_mm = _expected_spacing(expected_spacing_mm)

    @classmethod
    def from_json(cls, path):
        """Load an explicit, validated class-specific experimental preset.

        Validation provenance in the JSON documents where a preset was selected;
        loading it does not establish validity for a different classifier.
        """
        config = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise TypeError('The component preset must be a JSON object.')
        version = config.get('schema_version')
        if type(version) is not int or version not in (1, 2):
            raise ValueError('Unsupported component preset schema version.')
        if version == 2 and 'expected_spacing_mm' not in config:
            raise ValueError('Component preset schema 2 requires expected_spacing_mm.')
        if config.get('threshold_unit') != 'voxels':
            raise ValueError('Component thresholds must be expressed in voxels.')
        if type(config.get('removal_label')) is not int or config['removal_label'] != 0:
            raise ValueError('Removed voxels must become background label 0.')
        connectivity = config.get('connectivity')
        if isinstance(connectivity, dict) and version == 2:
            if set(connectivity) != {'1', '2', '3', '4', '5'} or any(
                    type(value) is not int or value not in (6, 26) for value in connectivity.values()):
                raise ValueError('Preset connectivity must specify 6 or 26 for tissue labels 1 through 5.')
            connectivity = {int(label): value for label, value in connectivity.items()}
        elif type(connectivity) is not int or connectivity not in (6, 26):
            raise ValueError('Preset connectivity must be 6 or 26, or a schema-2 tissue mapping.')
        values = config.get('min_size_voxels')
        if not isinstance(values, dict) or set(values) != {'1', '2', '3', '4', '5'}:
            raise ValueError('The preset must explicitly specify tissue labels 1 through 5.')
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError('Preset component sizes must be non-negative integers.')
        if 'expected_spacing_mm' in config and config['expected_spacing_mm'] is None:
            raise ValueError('An explicit expected_spacing_mm must contain three positive finite numbers.')
        return cls({int(label): value for label, value in values.items()}, connectivity,
                   config.get('expected_spacing_mm'))


class ConnectedComponentPostProcessing(pymia_fltr.Filter):
    """Apply label-wise connected-component filtering."""

    def __init__(self):
        """Initializes a new instance of the ImagePostProcessing class."""
        super().__init__()

    def execute(self, image: sitk.Image, params: ImagePostProcessingParameters = None) -> sitk.Image:
        """Removes small connected regions independently for each tissue label.

        Args:
            image (sitk.Image): The image.
            params (FilterParams): The parameters.

        Returns:
            sitk.Image: The post-processed image.
        """

        if params is None:
            params = ImagePostProcessingParameters()
        if not isinstance(params, ImagePostProcessingParameters):
            raise TypeError('Expected ImagePostProcessingParameters.')
        if params.expected_spacing_mm is not None:
            if not isinstance(image, sitk.Image):
                raise TypeError('image must be a SimpleITK image.')
            if image.GetDimension() != 3:
                raise ValueError('image must be a scalar three-dimensional label image.')
            if not np.allclose(image.GetSpacing(), params.expected_spacing_mm, atol=1e-6, rtol=0):
                raise ValueError(
                    'Component preset expects spacing {} mm, received {} mm. '
                    'Its voxel thresholds have not been validated at this resolution.'
                    .format(params.expected_spacing_mm, image.GetSpacing()))
        return filter_small_components(image, params.min_size_voxels, params.connectivity)

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'ConnectedComponentPostProcessing:\n' \
            .format(self=self)


class DenseCRFParams(pymia_fltr.FilterParams):
    """Dense CRF parameters."""
    def __init__(self, img_t1: sitk.Image, img_t2: sitk.Image, img_probability: sitk.Image):
        """Initializes a new instance of the DenseCRFParams

        Args:
            img_t1 (sitk.Image): The T1-weighted image.
            img_t2 (sitk.Image): The T2-weighted image.
            img_probability (sitk.Image): The posterior probability image.
        """
        self.img_t1 = img_t1
        self.img_t2 = img_t2
        self.img_probability = img_probability


class DenseCRF(pymia_fltr.Filter):
    """A dense conditional random field (dCRF).

    Implements the work of Krähenbühl and Koltun, Efficient Inference in Fully Connected CRFs
    with Gaussian Edge Potentials, 2012. The dCRF code is taken from https://github.com/lucasb-eyer/pydensecrf.
    """

    def __init__(self):
        """Initializes a new instance of the DenseCRF class."""
        super().__init__()

    def execute(self, image: sitk.Image, params: DenseCRFParams = None) -> sitk.Image:
        """Executes the dCRF regularization.

        Args:
            image (sitk.Image): The image (unused).
            params (FilterParams): The parameters.

        Returns:
            sitk.Image: The filtered image.
        """

        if params is None:
            raise ValueError('Parameters are required')

        img_t2 = sitk.GetArrayFromImage(params.img_t1)
        img_ir = sitk.GetArrayFromImage(params.img_t2)
        img_probability = sitk.GetArrayFromImage(params.img_probability)

        # some variables
        x = img_probability.shape[2]
        y = img_probability.shape[1]
        z = img_probability.shape[0]
        no_labels = img_probability.shape[3]

        img_probability = np.ascontiguousarray(np.rollaxis(img_probability, 3, 0))

        if crf is None:
            warnings.warn('pydensecrf is not installed, using a simplified CRF instead.')
            img_out = sitk.GetImageFromArray(np.argmax(simple_crf(img_probability), axis=0).astype(np.uint8))
            img_out.CopyInformation(params.img_t1)
            return img_out

        d = crf.DenseCRF(x * y * z, no_labels)  # width, height, nlabels
        U = crf_util.unary_from_softmax(img_probability)
        d.setUnaryEnergy(U)

        stack = np.stack([img_t2, img_ir], axis=3)

        # Create the pairwise bilateral term from the above images.
        # The two `s{dims,chan}` parameters are model hyper-parameters defining
        # the strength of the location and image content bi-laterals, respectively.

        # higher weight equals stronger
        pairwise_energy = crf_util.create_pairwise_bilateral(sdims=(1, 1, 1), schan=(1, 1), img=stack, chdim=3)

        # `compat` (Compatibility) is the "strength" of this potential.
        compat = 10
        # compat = np.array([1, 1], np.float32)
        # weight --> lower equals stronger
        # compat = np.array([[0, 10], [10, 1]], np.float32)

        d.addPairwiseEnergy(pairwise_energy, compat=compat,
                            kernel=crf.DIAG_KERNEL,
                            normalization=crf.NORMALIZE_SYMMETRIC)

        # add location only
        # pairwise_gaussian = crf_util.create_pairwise_gaussian(sdims=(.5,.5,.5), shape=(x, y, z))
        #
        # d.addPairwiseEnergy(pairwise_gaussian, compat=.3,
        #                     kernel=dcrf.DIAG_KERNEL,
        #                     normalization=dcrf.NORMALIZE_SYMMETRIC)

        # compatibility, kernel and normalization
        Q_unary = d.inference(10)
        # Q_unary, tmp1, tmp2 = d.startInference()
        #
        # for _ in range(10):
        #     d.stepInference(Q_unary, tmp1, tmp2)
        #     print(d.klDivergence(Q_unary) / (z* y*x))
        # kl2 = d.klDivergence(Q_unary) / (z* y*x)

        # The Q is now the approximate posterior, we can get a MAP estimate using argmax.
        map_soln_unary = np.argmax(Q_unary, axis=0)
        map_soln_unary = map_soln_unary.reshape((z, y, x))
        map_soln_unary = map_soln_unary.astype(np.uint8)  # convert to uint8 from int64
        # Saving int64 with SimpleITK corrupts the file for Windows, i.e. opening it raises an ITK error:
        # Unknown component type error: 0

        img_out = sitk.GetImageFromArray(map_soln_unary)
        img_out.CopyInformation(params.img_t1)
        return img_out
