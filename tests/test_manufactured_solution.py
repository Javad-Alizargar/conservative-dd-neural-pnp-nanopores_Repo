"""Independent residual checks for the analytic 1D manufactured solution."""

import numpy as np

from src.exact_pnp import exact_derivatives, fluxes, manufactured_sources


def test_manufactured_sources_match_pnp_residuals():
    debye = 0.05
    x = np.linspace(0.08, 0.92, 17)
    h = 1.0e-6
    center = exact_derivatives(x, debye=debye)
    rho, source_plus, source_minus = manufactured_sources(x, debye=debye)

    poisson = -(debye**2) * center["phi_xx"] - (center["cp"] - center["cm"])
    np.testing.assert_allclose(poisson, rho, rtol=1e-13, atol=1e-13)

    left = exact_derivatives(x - h, debye=debye)
    right = exact_derivatives(x + h, debye=debye)
    jp_left, jm_left = fluxes(left["phi_x"], left["cp"], left["cp_x"], left["cm"], left["cm_x"])
    jp_right, jm_right = fluxes(right["phi_x"], right["cp"], right["cp_x"], right["cm"], right["cm_x"])
    divergence_plus = (jp_right - jp_left) / (2.0 * h)
    divergence_minus = (jm_right - jm_left) / (2.0 * h)
    np.testing.assert_allclose(divergence_plus, source_plus, rtol=2e-8, atol=2e-7)
    np.testing.assert_allclose(divergence_minus, source_minus, rtol=2e-8, atol=2e-7)


def test_manufactured_concentrations_stay_positive():
    x = np.linspace(0.0, 1.0, 1001)
    values = exact_derivatives(x, debye=0.035)
    assert np.min(values["cp"]) > 0.0
    assert np.min(values["cm"]) > 0.0
