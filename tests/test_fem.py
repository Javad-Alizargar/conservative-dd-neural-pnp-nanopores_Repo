"""Regression tests for the axisymmetric Galerkin reference."""

import numpy as np

try:
    from src.axis_fem import solve
except ModuleNotFoundError:  # Also permit running next to axis_fem.py.
    from axis_fem import solve


def test_straight_cylinder_exact_fields_and_current():
    # For a uniform neutral cylinder j_+ = V and j_- = -V.
    for voltage in (-1.0, 0.0, 1.0):
        solution = solve(16, 8, voltage, taper=0.0, wall=0.0)
        exact = np.ones((17, 9, 3))
        exact[:, :, 0] = voltage * (0.5 - np.linspace(0, 1, 17)[:, None])
        np.testing.assert_allclose(solution["fields"], exact, atol=1e-12, rtol=0)
        for name in ("inlet", "outlet", "current"):
            np.testing.assert_allclose(solution[name], 2*np.pi*0.5**2*voltage,
                                       atol=1e-12, rtol=0)


def test_tapered_pore_reaction_balance_and_charge_reversal():
    positive = solve(20, 10, 1.0)
    reversed_polarity = solve(20, 10, -1.0, wall=0.5)
    assert positive["current"] > 0
    assert positive["residual"] < 1e-13
    assert abs(positive["inlet"] - positive["outlet"]) < 1e-11
    assert max(positive["cation_imbalance"],positive["anion_imbalance"]) < 1e-11
    assert np.min(positive["fields"][:, :, 1:]) > 0
    expected = positive["fields"][:, :, [0, 2, 1]]
    expected[:, :, 0] *= -1
    np.testing.assert_allclose(reversed_polarity["fields"], expected, atol=1e-11, rtol=0)
    assert abs(positive["current"] + reversed_polarity["current"]) < 1e-11


def test_tapered_wall_polarity_and_mesh_stability():
    # Negative wall derivative attracts cations at zero bias.
    equilibrium = solve(24, 12, 0.0)["fields"]
    assert abs(solve(48, 24, 0.0)["current"]) < 1.e-7
    assert equilibrium[12, -1, 0] < 0
    assert equilibrium[12, -1, 1] > 1 > equilibrium[12, -1, 2]
    for voltage in (-1.0, 1.0):
        states = [solve(nz, nz//2, voltage) for nz in (12, 24, 48)]
        currents = np.array([result["current"] for result in states])
        changes = abs(np.diff(currents))
        assert changes[1] < 0.35 * changes[0]
        assert changes[1] / abs(currents[-1]) < 1.1e-3
        fields = [result["fields"] for result in states]
        errors = [np.max(abs(fine[::2, ::2] - coarse))
                  for coarse, fine in zip(fields, fields[1:])]
        assert errors[1] < 0.5 * errors[0]
