"""Checks for the parameterized axisymmetric PNP sensitivity study."""
import numpy as np

from src import axis_fem as fem, axis_neural as nn


def test_joint_control_matches_concentration_derivatives_and_shares_potential_term():
    # At z = 1/3, prescribe logarithms and derivatives analytically.
    z = 1/3
    def trace(block, c, derivative):
        B = nn.basis(block, z, .2)
        t = np.zeros((B.shape[-1], 3))
        t[1] = derivative
        t[0] = np.r_[.1, np.log(c)] - z*t[1]
        return nn.fields(B, t)

    left = trace(0, (2., 3.), (1., 2., -2.))
    right = trace(1, (4., 5.), (-1., 1., 2.))
    (values,) = nn.interface_terms(left, right, "values")
    full = nn.interface_terms(left, right, "full")
    joint = nn.interface_terms(left, right, "joint_gradients")
    for terms in (joint, full):
        np.testing.assert_allclose(terms[0], values)
        np.testing.assert_allclose(terms[1], [8.])
    np.testing.assert_allclose(joint[2], [[0., -80.]], atol=1e-13)
    np.testing.assert_allclose(full[2], [[-30., 120.]])
    # With matched concentration and electric field, the two species
    # residuals agree up to their sign and have identical squared norms.
    right = trace(1, (2., 3.), (1., 1., 2.))
    np.testing.assert_allclose(nn.interface_terms(left, right, "full")[2],
                               -nn.interface_terms(left, right, "joint_gradients")[2])


def test_taper_controls_area_and_outward_normal():
    # phi = -z and c+ = c- = 1 give a uniform axial current density of 2.
    t = np.zeros((3, nn.basis(0, 0., 0.).shape[-1], 3))
    t[:, 1, 0] = -1.
    for a in (0., .15, .20):
        metrics = nn.diagnostics(t, taper=a)
        np.testing.assert_allclose(metrics["current"], 2*np.pi*(.25 + a*a/2), atol=1e-13)
        np.testing.assert_allclose(metrics["wall"], a*np.pi / np.hypot(1., a*np.pi), atol=1e-13)


def test_screening_in_poisson_and_displacement_diagnostics():
    B = nn.basis(0, [.05, .2], [0., .11])
    t = np.zeros((3, B.shape[-1], 3))
    t[:, 3, 0] = 1.  # phi contains r^2, whose cylindrical Laplacian equals 4.
    t[:, 1, 0] = [-1., -3., -2.]
    for eps in (.10, .18):
        np.testing.assert_allclose(nn.fields(B, t[0], epsilon=eps)[-1], -4*eps**2)
        metrics = nn.diagnostics(t, epsilon=eps)
        np.testing.assert_allclose(metrics["displacement_jump"], 2*eps**2)


def test_reflected_element_diagonals_agree_under_refinement():
    # Reflect z, voltage, radius profile and the signed current together.
    for V in (1, -1):
        differences = []
        for nz in (12, 24):
            direct = fem.solve(nz, nz//2, V, taper=.15)["current"]
            reflected = -fem.solve(nz, nz//2, -V, taper=-.15)["current"]
            assert direct*V > 0 and reflected*V > 0
            differences.append(abs(direct-reflected))
        assert differences[1] < differences[0]
