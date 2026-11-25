"""Behavioral checks for label-wise 3-D connected-component filtering.

These deliberately small volumes exercise anatomical-label preservation,
connectivity, size boundaries and the public image contract. They require no
course data, ground-truth image or trained model.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk


SOURCE_ROOT = Path(os.environ.get(
    "MIALAB_CC_MODULE_ROOT",
    str(Path(__file__).resolve().parents[1]),
))
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from mialab.filtering.connected_components import filter_small_components
from mialab.filtering.postprocessing import ConnectedComponentPostProcessing, ImagePostProcessingParameters
from mialab.utilities.pipeline_utilities import post_process


def make_image(array: np.ndarray, *, physical_geometry: bool = False) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    if physical_geometry:
        image.SetSpacing((0.7, 1.4, 3.1))
        image.SetOrigin((11.0, -22.0, 3.5))
        image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    return image


class ConnectedComponentFilterTests(unittest.TestCase):
    def assert_image_contract(self, result: sitk.Image, original: sitk.Image) -> None:
        self.assertIsInstance(result, sitk.Image)
        self.assertEqual(result.GetDimension(), 3)
        self.assertEqual(result.GetNumberOfComponentsPerPixel(), 1)
        self.assertEqual(result.GetPixelID(), original.GetPixelID())
        self.assertEqual(result.GetSize(), original.GetSize())
        self.assertEqual(result.GetSpacing(), original.GetSpacing())
        self.assertEqual(result.GetOrigin(), original.GetOrigin())
        self.assertEqual(result.GetDirection(), original.GetDirection())

    def assert_array_equal(self, result: sitk.Image, expected: np.ndarray) -> None:
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result), expected)

    def test_keeps_two_large_bilateral_regions_and_removes_small_island(self):
        array = np.zeros((8, 12, 16), dtype=np.uint8)
        array[1:3, 1:3, 1:3] = 3
        array[1:3, 7:9, 11:13] = 3
        array[6, 10, 14] = 3
        expected = array.copy()
        expected[6, 10, 14] = 0

        result = filter_small_components(make_image(array), min_size_voxels=4)

        self.assert_array_equal(result, expected)
        self.assertEqual(np.count_nonzero(sitk.GetArrayFromImage(result) == 3), 16)

    def test_touching_different_anatomical_classes_do_not_form_one_component(self):
        array = np.zeros((6, 6, 8), dtype=np.uint8)
        array[1:3, 1:3, 1:3] = 1
        array[1, 1:4, 3] = 2  # Three voxels; one touches class 1 by a face.
        expected = array.copy()
        expected[expected == 2] = 0

        result = filter_small_components(make_image(array), min_size_voxels=4)

        self.assert_array_equal(result, expected)

    def test_component_equal_to_threshold_survives_but_one_voxel_smaller_does_not(self):
        array = np.zeros((4, 4, 12), dtype=np.uint8)
        array[1, 1, 1:4] = 4
        array[1, 1, 7:11] = 4
        expected = array.copy()
        expected[1, 1, 1:4] = 0

        result = filter_small_components(make_image(array), min_size_voxels=4)

        self.assert_array_equal(result, expected)

    def test_corner_contacts_join_only_under_26_connectivity(self):
        array = np.zeros((5, 5, 5), dtype=np.uint8)
        array[1, 1, 1] = array[2, 2, 2] = array[3, 3, 3] = 2
        image = make_image(array)

        face_connected = filter_small_components(image, min_size_voxels=3, connectivity=6)
        fully_connected = filter_small_components(image, min_size_voxels=3, connectivity=26)

        self.assert_array_equal(face_connected, np.zeros_like(array))
        self.assert_array_equal(fully_connected, array)

    def test_per_class_thresholds_and_unspecified_classes_preserve_anatomical_ids(self):
        array = np.zeros((7, 8, 10), dtype=np.uint8)
        array[1, 1, 1:3] = 1
        array[1, 3, 1:3] = 2
        array[2, 5, 5] = 3
        array[3, 5, 5] = 4
        array[5, 6, 8] = 5
        expected = array.copy()
        expected[expected == 1] = 0

        result = filter_small_components(make_image(array), min_size_voxels={1: 3, 2: 2})

        self.assert_array_equal(result, expected)
        self.assertEqual(set(np.unique(sitk.GetArrayFromImage(result))), {0, 2, 3, 4, 5})

    def test_connectivity_can_differ_by_tissue_without_joining_other_labels(self):
        array = np.zeros((8, 9, 10), dtype=np.int16)
        array[1, 1, 1] = array[2, 2, 2] = array[3, 3, 3] = 3
        array[1, 5, 5] = array[2, 6, 6] = array[3, 7, 7] = 5
        array[6, 1, 1] = array[6, 2, 2] = 2
        expected = array.copy()
        expected[expected == 5] = 0
        expected[expected == 2] = 0
        image = make_image(array, physical_geometry=True)
        # Only hippocampus uses corner contacts; unspecified grey matter uses 6.
        once = filter_small_components(image, 3, connectivity={3: 26, 5: 6})
        twice = filter_small_components(once, 3, connectivity={3: 26, 5: 6})
        self.assert_array_equal(once, expected)
        self.assert_array_equal(twice, expected)
        self.assert_array_equal(image, array)
        self.assert_image_contract(once, image)

    def test_invalid_per_tissue_connectivity_is_rejected_even_when_filter_disabled(self):
        image = make_image(np.zeros((3, 4, 5), dtype=np.uint8))
        for mapping in ({0: 6}, {6: 6}, {True: 6}, {1.0: 6}, {'3': 26},
                        {3: 18}, {3: True}, {3: 6.0}, {3: None}, {3: '26'}):
            with self.subTest(mapping=mapping):
                with self.assertRaises((TypeError, ValueError)):
                    filter_small_components(image, connectivity=mapping)

    def test_threshold_zero_and_one_are_identity_for_supported_integer_dtypes(self):
        original = np.random.default_rng(71).integers(0, 6, size=(5, 6, 7))
        for dtype in (np.uint8, np.uint16, np.int16, np.int32):
            for threshold in (0, 1):
                for connectivity in (6, 26):
                    with self.subTest(dtype=np.dtype(dtype).name, threshold=threshold, connectivity=connectivity):
                        array = original.astype(dtype)
                        image = make_image(array, physical_geometry=True)
                        result = filter_small_components(image, threshold, connectivity)
                        self.assert_array_equal(result, array)
                        self.assert_image_contract(result, image)
                        self.assert_array_equal(image, array)

    def test_nonidentity_filter_preserves_dtype_physical_geometry_and_input(self):
        array = np.zeros((6, 7, 8), dtype=np.int16)
        array[1:3, 1:3, 1:3] = 5
        array[4, 5, 6] = 5
        image = make_image(array, physical_geometry=True)
        expected = array.copy()
        expected[4, 5, 6] = 0

        result = filter_small_components(image, min_size_voxels=3)

        self.assert_array_equal(result, expected)
        self.assert_image_contract(result, image)
        self.assert_array_equal(image, array)

    def test_background_only_volume_remains_empty(self):
        array = np.zeros((3, 4, 5), dtype=np.uint8)
        image = make_image(array, physical_geometry=True)

        result = filter_small_components(image, min_size_voxels=100, connectivity=26)

        self.assert_array_equal(result, array)
        self.assert_image_contract(result, image)

    def test_repeated_filtering_is_idempotent(self):
        array = np.zeros((8, 9, 10), dtype=np.uint8)
        array[1:3, 1:3, 1:3] = 1
        array[5, 6, 7] = 1
        array[3:5, 5:7, 2:4] = 4
        array[6, 1, 1:3] = 4
        image = make_image(array)

        once = filter_small_components(image, min_size_voxels={1: 4, 4: 5}, connectivity=26)
        twice = filter_small_components(once, min_size_voxels={1: 4, 4: 5}, connectivity=26)

        self.assert_array_equal(twice, sitk.GetArrayFromImage(once))
        self.assert_image_contract(twice, image)

    def test_thresholds_for_absent_classes_do_not_remove_present_classes(self):
        array = np.zeros((4, 5, 6), dtype=np.uint8)
        array[1, 2, 3] = 2
        image = make_image(array)

        result = filter_small_components(image, min_size_voxels={1: 1000, 5: 1000})

        self.assert_array_equal(result, array)

    def test_pipeline_adapters_keep_baseline_opening_and_component_filtering_separate(self):
        array = np.zeros((5, 6, 8), dtype=np.uint8)
        array[1, 1, 1:3] = 3
        array[3, 4, 6] = 5
        expected = array.copy()
        expected[3, 4, 6] = 0
        image = make_image(array, physical_geometry=True)
        adapter = ConnectedComponentPostProcessing()

        self.assert_array_equal(adapter.execute(image), array)
        direct = adapter.execute(image, ImagePostProcessingParameters(min_size_voxels=2, connectivity=6))
        baseline = post_process(SimpleNamespace(id_="synthetic"), image, None)
        opened = post_process(SimpleNamespace(id_="synthetic"), image, None, simple_post=True)
        integrated = post_process(SimpleNamespace(id_="synthetic"), image, None, simple_post=True,
                                  min_component_size=2, component_connectivity=6)

        self.assert_array_equal(direct, expected)
        self.assert_array_equal(baseline, array)
        self.assert_array_equal(opened, np.zeros_like(array))
        self.assert_image_contract(opened, image)
        self.assert_array_equal(integrated, expected)
        self.assert_image_contract(integrated, image)
        self.assert_array_equal(image, array)

    def test_json_preset_loads_class_thresholds_and_pipeline_applies_it(self):
        preset = {
            "schema_version": 1,
            "connectivity": 6,
            "threshold_unit": "voxels",
            "removal_label": 0,
            "min_size_voxels": {"1": 2, "2": 0, "3": 0, "4": 0, "5": 0},
            "status": "experimental_validation",
        }
        array = np.zeros((6, 7, 9), dtype=np.uint8)
        array[1, 1, 1:3] = 1  # This class-1 component meets the two-voxel threshold.
        array[4, 5, 7] = 1  # This class-1 singleton must be removed.
        array[4, 5, 8] = 2  # An adjacent class-2 singleton has a zero threshold.
        expected = array.copy()
        expected[4, 5, 7] = 0
        image = make_image(array, physical_geometry=True)
        with tempfile.TemporaryDirectory(prefix="mialab-cc-preset-") as directory:
            path = Path(directory) / "experimental.json"
            path.write_text(json.dumps(preset), encoding="utf-8")

            parameters = ImagePostProcessingParameters.from_json(path)
            self.assertIsInstance(parameters, ImagePostProcessingParameters)
            self.assertEqual(parameters.min_size_voxels, {1: 2, 2: 0, 3: 0, 4: 0, 5: 0})
            self.assertTrue(all(type(label) is int for label in parameters.min_size_voxels))
            self.assertEqual(parameters.connectivity, 6)
            direct = ConnectedComponentPostProcessing().execute(image, parameters)
            integrated = post_process(SimpleNamespace(id_="synthetic"), image, None,
                                      simple_post=True, component_config=str(path))
            baseline = post_process(SimpleNamespace(id_="synthetic"), image, None)

            self.assert_array_equal(direct, expected)
            self.assert_array_equal(integrated, expected)
            self.assert_array_equal(baseline, array)
            self.assert_image_contract(integrated, image)
            self.assert_array_equal(image, array)
            for explicit_override in ({"min_component_size": 0}, {"min_component_size": {1: 2}},
                                      {"component_connectivity": 6}, {"component_connectivity": 26}):
                with self.subTest(explicit_override=explicit_override):
                    with self.assertRaises(ValueError):
                        post_process(SimpleNamespace(id_="synthetic"), image, None,
                                     simple_post=True, component_config=str(path), **explicit_override)

    def test_json_preset_rejects_invalid_schema_units_labels_and_thresholds(self):
        valid = {
            "schema_version": 1,
            "connectivity": 6,
            "threshold_unit": "voxels",
            "removal_label": 0,
            "min_size_voxels": {"1": 2, "2": 0, "3": 0, "4": 0, "5": 0},
            "status": "experimental_validation",
        }
        cases = []
        for field, value in (("schema_version", 2), ("schema_version", True),
                             ("threshold_unit", "mm3"), ("removal_label", 1),
                             ("removal_label", False), ("connectivity", 18),
                             ("connectivity", True)):
            payload = json.loads(json.dumps(valid))
            payload[field] = value
            cases.append((f"{field}={value!r}", payload))
        for label, value in (("1", True), ("1", -1), ("1", 2.0), ("1", "2"),
                             ("0", 2), ("6", 2), ("01", 2)):
            payload = json.loads(json.dumps(valid))
            payload["min_size_voxels"][label] = value
            cases.append((f"threshold[{label!r}]={value!r}", payload))
        missing_class = json.loads(json.dumps(valid))
        del missing_class["min_size_voxels"]["5"]
        cases.append(("missing_class_5", missing_class))
        empty_mapping = json.loads(json.dumps(valid))
        empty_mapping["min_size_voxels"] = {}
        cases.append(("empty_threshold_mapping", empty_mapping))
        cases.append(("non_object_document", []))

        with tempfile.TemporaryDirectory(prefix="mialab-cc-invalid-preset-") as directory:
            path = Path(directory) / "invalid.json"
            for name, payload in cases:
                with self.subTest(case=name):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises((TypeError, ValueError)):
                        ImagePostProcessingParameters.from_json(path)
            path.write_text("{invalid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                ImagePostProcessingParameters.from_json(path)

    def test_invalid_scalar_thresholds_are_rejected(self):
        image = make_image(np.zeros((3, 4, 5), dtype=np.uint8))
        for threshold, exception in ((-1, ValueError), (True, TypeError), (False, TypeError),
                                     (2.5, TypeError), (2.0, TypeError), ("2", TypeError),
                                     (None, TypeError), ([2], TypeError)):
            with self.subTest(threshold=threshold):
                with self.assertRaises(exception):
                    filter_small_components(image, min_size_voxels=threshold)

    def test_spacing_guard_accepts_calibrated_resolution_and_small_header_roundoff(self):
        array = np.zeros((5, 6, 8), dtype=np.uint8)
        array[1, 1, 1:3] = 1
        array[3, 4, 6] = 1
        expected = array.copy()
        expected[3, 4, 6] = 0
        params = ImagePostProcessingParameters({1: 2}, expected_spacing_mm=(1, 1, 1))
        for spacing in ((1.0, 1.0, 1.0), (1.0 + 0.5e-6, 1.0, 1.0)):
            with self.subTest(spacing=spacing):
                image = make_image(array)
                image.SetSpacing(spacing)
                result = ConnectedComponentPostProcessing().execute(image, params)
                self.assert_array_equal(result, expected)
                self.assert_image_contract(result, image)
                self.assert_array_equal(image, array)

    def test_guarded_preset_rejects_other_resolution_through_existing_pipeline(self):
        preset = {
            "schema_version": 2, "expected_spacing_mm": [1.0, 1.0, 1.0],
            "connectivity": 6, "threshold_unit": "voxels", "removal_label": 0,
            "min_size_voxels": {"1": 2, "2": 0, "3": 0, "4": 0, "5": 0},
        }
        array = np.zeros((4, 5, 6), dtype=np.uint8)
        array[1, 2, 3] = 1
        with tempfile.TemporaryDirectory(prefix="mialab-cc-spacing-") as directory:
            path = Path(directory) / "guarded.json"
            path.write_text(json.dumps(preset), encoding="utf-8")
            params = ImagePostProcessingParameters.from_json(path)
            self.assertEqual(params.expected_spacing_mm, (1.0, 1.0, 1.0))
            matched = post_process(SimpleNamespace(id_="matching"), make_image(array), None,
                                   simple_post=True, component_config=str(path))
            self.assert_array_equal(matched, np.zeros_like(array))
            for spacing in ((2.0, 2.0, 2.0), (0.5, 1.0, 2.0), (1.0 + 2e-6, 1.0, 1.0)):
                with self.subTest(spacing=spacing):
                    image = make_image(array)
                    image.SetSpacing(spacing)
                    with self.assertRaisesRegex(ValueError, 'voxel thresholds.*resolution'):
                        post_process(SimpleNamespace(id_="mismatch"), image, None,
                                     simple_post=True, component_config=str(path))
                    self.assert_array_equal(image, array)
                    self.assertEqual(image.GetSpacing(), spacing)

    def test_spacing_metadata_and_schema_two_reject_invalid_values(self):
        valid = {
            "schema_version": 2, "expected_spacing_mm": [1, 1, 1],
            "connectivity": 6, "threshold_unit": "voxels", "removal_label": 0,
            "min_size_voxels": {str(label): 0 for label in range(1, 6)},
        }
        cases = (None, [], [1, 1], [1, 1, 1, 1], '1,1,1', [True, 1, 1],
                 ['1', 1, 1], [0, 1, 1], [-1, 1, 1], [float('nan'), 1, 1],
                 [float('inf'), 1, 1], [float('-inf'), 1, 1])
        with tempfile.TemporaryDirectory(prefix="mialab-cc-spacing-invalid-") as directory:
            path = Path(directory) / "invalid.json"
            for spacing in cases:
                with self.subTest(spacing=spacing):
                    preset = dict(valid, expected_spacing_mm=spacing)
                    path.write_text(json.dumps(preset), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ImagePostProcessingParameters.from_json(path)
            missing = dict(valid)
            del missing['expected_spacing_mm']
            path.write_text(json.dumps(missing), encoding="utf-8")
            with self.assertRaises(ValueError):
                ImagePostProcessingParameters.from_json(path)
        for spacing in cases[1:]:
            with self.subTest(direct_spacing=spacing):
                with self.assertRaises(ValueError):
                    ImagePostProcessingParameters(expected_spacing_mm=spacing)

    def test_schema_two_tissue_connectivity_round_trips_through_pipeline(self):
        preset = {
            "schema_version": 2, "expected_spacing_mm": [1, 1, 1],
            "connectivity": {"1": 6, "2": 6, "3": 26, "4": 6, "5": 6},
            "threshold_unit": "voxels", "removal_label": 0,
            "min_size_voxels": {str(label): 3 for label in range(1, 6)},
        }
        array = np.zeros((7, 8, 9), dtype=np.uint8)
        array[1, 1, 1] = array[2, 2, 2] = array[3, 3, 3] = 3
        array[1, 4, 4] = array[2, 5, 5] = array[3, 6, 6] = 5
        expected = array.copy()
        expected[expected == 5] = 0
        with tempfile.TemporaryDirectory(prefix="mialab-cc-tissue-connectivity-") as directory:
            path = Path(directory) / "mixed.json"
            path.write_text(json.dumps(preset), encoding='utf-8')
            params = ImagePostProcessingParameters.from_json(path)
            self.assertEqual(params.connectivity, {1: 6, 2: 6, 3: 26, 4: 6, 5: 6})
            result = post_process(SimpleNamespace(id_='mixed'), make_image(array), None,
                                  simple_post=True, component_config=str(path))
            self.assert_array_equal(result, expected)
            for invalid in ({'1': 6}, dict(preset['connectivity'], **{'3': True}),
                            dict(preset['connectivity'], **{'3': 18}),
                            dict(preset['connectivity'], **{'0': 6}),
                            dict(preset['connectivity'], **{'3': 26.0})):
                with self.subTest(connectivity=invalid):
                    path.write_text(json.dumps(dict(preset, connectivity=invalid)), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        ImagePostProcessingParameters.from_json(path)

    def test_spacing_guard_keeps_readable_input_errors(self):
        params = ImagePostProcessingParameters(expected_spacing_mm=(1, 1, 1))
        for invalid in (None, np.zeros((3, 4, 5), dtype=np.uint8), 'image'):
            with self.subTest(type=type(invalid).__name__):
                with self.assertRaises(TypeError):
                    ConnectedComponentPostProcessing().execute(invalid, params)
        image = sitk.GetImageFromArray(np.zeros((4, 5), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, 'three-dimensional'):
            ConnectedComponentPostProcessing().execute(image, params)

    def test_invalid_threshold_mapping_keys_and_values_are_rejected(self):
        image = make_image(np.zeros((3, 4, 5), dtype=np.uint8))
        cases = (({0: 1}, ValueError), ({6: 1}, ValueError), ({-1: 1}, ValueError),
                 ({True: 1}, TypeError), ({1.0: 1}, TypeError), ({"1": 1}, TypeError),
                 ({1: -1}, ValueError), ({1: True}, TypeError), ({1: 1.5}, TypeError))
        for thresholds, exception in cases:
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(exception):
                    filter_small_components(image, min_size_voxels=thresholds)

    def test_unsupported_connectivity_is_rejected(self):
        image = make_image(np.zeros((3, 4, 5), dtype=np.uint8))
        for connectivity in (0, 1, 4, 8, 18, 27, -6, True, False, 6.0, "6", None):
            with self.subTest(connectivity=connectivity):
                with self.assertRaises((TypeError, ValueError)):
                    filter_small_components(image, connectivity=connectivity)

    def test_invalid_dimension_and_vector_images_are_rejected(self):
        images = (
            sitk.GetImageFromArray(np.zeros((4, 5), dtype=np.uint8)),
            sitk.GetImageFromArray(np.zeros((2, 3, 4, 5), dtype=np.uint8), isVector=False),
            sitk.GetImageFromArray(np.zeros((3, 4, 5, 2), dtype=np.uint8), isVector=True),
        )
        for image in images:
            with self.subTest(dimension=image.GetDimension(), components=image.GetNumberOfComponentsPerPixel()):
                with self.assertRaises(ValueError):
                    filter_small_components(image)

    def test_single_component_vector_is_rejected_on_both_paths(self):
        image = sitk.GetImageFromArray(np.zeros((3, 4, 5, 1), dtype=np.uint8), isVector=True)
        self.assertEqual(image.GetNumberOfComponentsPerPixel(), 1)
        for threshold in (0, 2):
            with self.subTest(threshold=threshold):
                with self.assertRaises((TypeError, ValueError)):
                    filter_small_components(image, min_size_voxels=threshold)

    def test_noninteger_images_unknown_labels_and_wrong_input_types_are_rejected(self):
        for value in (0.0, 1.5, np.nan):
            with self.subTest(float_value=value):
                image = sitk.GetImageFromArray(np.full((3, 4, 5), value, dtype=np.float32))
                with self.assertRaises(TypeError):
                    filter_small_components(image)
        for label in (-1, 6, 255):
            with self.subTest(unknown_label=label):
                image = make_image(np.full((3, 4, 5), label, dtype=np.int16))
                with self.assertRaises(ValueError):
                    filter_small_components(image)  # Validation must also run on the default identity path.
        for value in (None, np.zeros((3, 4, 5), dtype=np.uint8), [[[0]]], "image"):
            with self.subTest(input_type=type(value).__name__):
                with self.assertRaises(TypeError):
                    filter_small_components(value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
