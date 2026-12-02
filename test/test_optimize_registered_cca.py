import unittest

import numpy as np
import SimpleITK as sitk

from evaluate_registered_cca import native_dice
from mialab.filtering.connected_components import filter_small_components
from optimize_registered_cca import component_counts, score_cutoffs, select_setting


class TestCutoffSearch(unittest.TestCase):
    def test_fast_score_matches_filter_on_native_grid(self):
        labels = np.zeros((6, 7, 8), dtype=np.uint8)
        labels[0, 3, 2:6] = [1, 2, 3, 5]
        labels[1, 1, 1] = labels[2, 2, 2] = labels[4, 5, 6] = 4
        raw = sitk.GetImageFromArray(labels)
        labels[4, 5, 6] = 0
        ref = sitk.GetImageFromArray(labels)
        transform = sitk.TranslationTransform(3, [0.75, 0, 0])
        ref = sitk.Resample(ref, raw, transform, sitk.sitkNearestNeighbor, 0)
        candidates = {}
        for conn in (6, 26):
            stats = component_counts(raw, ref, transform, 4, conn)
            candidates[conn] = [stats]
            for cutoff in range(5):
                filtered = filter_small_components(raw, {4: cutoff}, conn)
                self.assertAlmostEqual(score_cutoffs(stats, cutoff),
                                       native_dice(filtered, ref, transform)[4])
        self.assertEqual(select_setting(candidates, [0]), (26, 2))


if __name__ == "__main__":
    unittest.main()
