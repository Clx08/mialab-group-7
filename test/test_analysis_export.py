import unittest

import numpy as np
import SimpleITK as sitk

from evaluate_registered_cca import tissue_metrics


class AnalysisExportTests(unittest.TestCase):
    def test_counts_expose_false_positives_and_misses(self):
        ref = sitk.GetImageFromArray(np.array([[[0, 1, 2, 3, 4, 4, 5]]], dtype=np.uint8))
        pred = sitk.GetImageFromArray(np.array([[[4, 1, 2, 3, 4, 0, 0]]], dtype=np.uint8))
        metrics = tissue_metrics(pred, ref)
        self.assertEqual(tuple(metrics[4][k] for k in ("TP", "FP", "FN", "TN")), (1, 1, 1, 4))
        self.assertEqual(metrics[4]["DICE"], .5)
        self.assertAlmostEqual(metrics[4]["IOU"], 1/3)
        self.assertIsNone(metrics[5]["PRECISION"])
        self.assertEqual(metrics[5]["RECALL"], 0)
