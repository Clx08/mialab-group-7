import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_results import TISSUES, plot_scores, read_paired_scores


class TestDicePlot(unittest.TestCase):
    def test_pairing_uses_subject_ids_even_when_order_changes(self):
        rows = [f"{subject}{suffix};{label};{value}" for subject, suffix, value in
                [("B", "-PP", .35), ("A", "", .5), ("A", "-PP", .55), ("B", "", .4)]
                for label in TISSUES]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            path.write_text("SUBJECT;LABEL;DICE\n" + "\n".join(rows), encoding="utf-8")
            scores = read_paired_scores(path)
            np.testing.assert_allclose(scores[:, 0, :], [[.5, .55], [.4, .35]])
            fig = plot_scores(scores, "CCA")
            self.addCleanup(plt.close, fig)
            self.assertLess(fig.axes[1].get_xlim()[0], -.05)
            self.assertGreater(fig.axes[1].get_xlim()[1], .05)
            path.write_text("SUBJECT;LABEL;DICE\n" + "\n".join(rows[:-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing"):
                read_paired_scores(path)


if __name__ == "__main__":
    unittest.main()
