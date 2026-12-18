"""Check the fixed-grid timing comparison and wall-inclusive flux diagnostic."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import run_assessment_sensitivity as assessment
from src.residual_pnp_2d import make_block

import numpy as np


class AssessmentSensitivityTests(unittest.TestCase):
    def test_coarsest_joint_pass_includes_equalities(self):
        errors = {"13x9": (0.01, 0.12), "17x11": (0.11, 0.02),
                  "21x13": (0.1, 0.1), "25x15": (0.01, 0.02)}
        self.assertEqual(assessment.select_grid(errors, 0.1, 0.1), "21x13")

    def test_untimed_finer_grid_cannot_qualify(self):
        errors = {assessment.grid(size): (0.2, 0.01) for size in assessment.CANDIDATES}
        errors["33x21"] = (0.02, 0.01)
        with self.assertRaisesRegex(ValueError, "No timed SG"):
            assessment.select_grid(errors, 0.1, 0.1)

    def test_all_nine_times_are_pooled_before_taking_the_median(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timings.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["solver", "case", "replicate", "wall_time_repeats_s"])
                for i, size in enumerate(assessment.CANDIDATES):
                    writer.writerow(["SG finite volume", assessment.grid(size), "median of 7",
                                     json.dumps(list(range(i + 1, i + 8)))])
                for seed, times in zip(assessment.SEEDS, ([1, 2, 9], [3, 4, 8], [5, 6, 7])):
                    writer.writerow(["conservative DD neural collocation", "3 subdomains",
                                     f"seed {seed}; median of 3 timings", json.dumps(times)])
            pooled, sg = assessment.recorded_medians(path)
            self.assertEqual(pooled, 5)
            self.assertEqual(sg, {"13x9": 4, "17x11": 5, "21x13": 6, "25x15": 7})

    def test_dense_sample_includes_both_walls_and_species(self):
        blocks = [make_block(0.0, 0.5), make_block(0.5, 1.0)]
        for species, endpoint in [(1, 0.0), (2, 1.0)]:
            coeffs = [np.zeros((3, block.nfeat)) for block in blocks]
            # At x=0.5 use u=(x-0.5)*y or u=(x-0.5)*(1-y), so c=1 and
            # the absolute jump in normal flux is exactly y or 1-y.
            a, b = (0, 1) if endpoint else (1, -1)
            coeffs[1][species, :4] = [-0.5 * a, a, -0.5 * b, b]
            model = SimpleNamespace(blocks=blocks, coeffs=coeffs)
            self.assertEqual(assessment.dense_jump(model), (1.0, endpoint))

    def test_single_domain_has_no_jump_statistic(self):
        model = SimpleNamespace(blocks=[make_block(0.0, 1.0)])
        self.assertEqual(assessment.dense_jump(model), (None, None))
