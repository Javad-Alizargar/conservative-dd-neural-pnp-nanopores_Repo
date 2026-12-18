"""Focused sign and equilibrium checks for the PNP flux implementations."""

from __future__ import annotations

import unittest

import numpy as np

from src.residual_pnp_2d import eval_block, fluxes as continuous_fluxes, make_block
from src.sg_pnp import sg_fluxes
from src.sg_pnp_2d import sg_edge_fluxes


class FluxSignTests(unittest.TestCase):
    def test_one_dimensional_sg_preserves_boltzmann_equilibrium(self):
        phi = np.array([-0.7, -0.2, 0.15, 0.8])
        cp = np.exp(-phi)
        cm = np.exp(phi)

        jp, jm = sg_fluxes(phi, cp, cm, h=0.25)

        np.testing.assert_allclose(jp, 0.0, atol=2e-14, rtol=0.0)
        np.testing.assert_allclose(jm, 0.0, atol=2e-14, rtol=0.0)

    def test_one_dimensional_field_drives_opposite_valences_oppositely(self):
        phi = np.array([0.0, 0.2])
        concentration = np.ones(2)

        jp, jm = sg_fluxes(phi, concentration, concentration, h=0.5)

        self.assertLess(float(jp[0]), 0.0)
        self.assertGreater(float(jm[0]), 0.0)
        self.assertAlmostEqual(float(jp[0]), -0.4, places=13)
        self.assertAlmostEqual(float(jm[0]), 0.4, places=13)

    def test_two_dimensional_sg_preserves_boltzmann_equilibrium(self):
        x = np.array([-0.4, 0.1, 0.65])[:, None]
        y = np.array([-0.2, 0.3, 0.9])[None, :]
        phi = x + 0.35 * y
        cp = np.exp(-phi)
        cm = np.exp(phi)

        flux_components = sg_edge_fluxes(phi, cp, cm, hx=0.5, hy=0.5)

        for component in flux_components:
            np.testing.assert_allclose(component, 0.0, atol=2e-14, rtol=0.0)

    def test_continuous_log_concentration_fluxes_preserve_equilibrium(self):
        phi_x = np.array([0.4, -0.7])
        phi_y = np.array([-0.2, 0.3])
        vals = {
            "cp": np.exp(np.array([-0.1, 0.2])),
            "cm": np.exp(np.array([0.1, -0.2])),
        }
        ders = {
            "phi_x": phi_x,
            "phi_y": phi_y,
            "up_x": -phi_x,
            "up_y": -phi_y,
            "um_x": phi_x,
            "um_y": phi_y,
        }

        for component in continuous_fluxes(vals, ders):
            np.testing.assert_allclose(component, 0.0, atol=0.0, rtol=0.0)

        block = make_block(0.0, 1.0, nx=3, ny=3)
        coeff = np.zeros((3, block.nfeat))
        coeff[1, 0] = 5.0
        with self.assertRaises(FloatingPointError):
            eval_block(block, coeff, np.asarray([0.5]), np.asarray([0.5]))


if __name__ == "__main__":
    unittest.main()
