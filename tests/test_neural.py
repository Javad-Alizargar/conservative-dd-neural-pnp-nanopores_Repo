"""Independent checks of the cylindrical collocation basis and diagnostics."""

from unittest.mock import patch

import numpy as np

try:
    from src import axis_neural as neural
except ModuleNotFoundError:  # Standalone verification beside axis_neural.py
    import axis_neural as neural


def test_even_gaussians_and_laplacian_on_and_off_axis():
    # Independent hyperbolic-cosine form of the reflected Gaussian pairs.
    # Check every column, including centers that lie on the axis.
    for k, (a, b) in enumerate(zip(neural.EDGES, neural.EDGES[1:])):
        z = (a + (b-a) * np.array([0.25, 0.45, 0.82]))[:, None]
        r = np.array([0.0, 0.12, 0.28])[:, None]
        zc, fraction = np.meshgrid(np.linspace(a, b, 7), np.linspace(0, 1, 6))
        rc = (fraction * neural.radius(zc)).ravel()
        sz, sr = 0.15, 0.32 * neural.radius(b)
        dz = z - zc.ravel()
        u = r * rc / sr**2
        g = np.exp(-0.5*((dz/sz)**2 + (r*r + rc*rc)/sr**2)) * np.cosh(u)
        log_r = (rc * np.tanh(u) - r) / sr**2
        f_r = g * log_r
        f_rr = g * (log_r**2 - 1/sr**2 + (rc/sr**2 / np.cosh(u))**2)
        f_zz = g * ((dz/sz**2)**2 - 1/sz**2)
        lap = f_zz + f_rr
        lap[0] += f_rr[0]  # lim_{r -> 0} f_r/r = f_rr
        lap[1:] += f_r[1:] / r[1:]
        expected = np.stack([g, -dz*g/sz**2, f_r, lap])
        actual = neural.basis(k, z, r)
        np.testing.assert_allclose(actual[:, :, 4:], expected, atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(actual[2, 0], 0.0, atol=1e-15)
        np.testing.assert_allclose(actual[3, :, :4], np.tile([0, 0, 2, 4], (3, 1)))


def test_uniform_neutral_cylinder_exact_flux_and_total_current():
    def cylinder(z):
        return np.full_like(z, 0.5, dtype=float)

    with patch.object(neural, "radius", cylinder), patch.object(neural, "slope", np.zeros_like), \
            patch.object(neural, "wall_data", np.zeros_like):
        z = np.linspace(0.0, 1.0/3, 9)
        r = np.linspace(0.0, 0.5, 9)
        basis = neural.basis(0, z, r)
        for voltage in (-1.0, 1.0):
            theta = np.zeros((3, basis.shape[-1], 3))
            theta[:, 0, 0], theta[:, 1, 0] = voltage / 2, -voltage
            q, _, _, jz, jr, div, poisson = neural.fields(basis, theta[0])
            np.testing.assert_allclose(q[:, 0], voltage * (0.5 - z), atol=1e-14)
            np.testing.assert_allclose(np.exp(q[:, 1:]), 1.0)
            np.testing.assert_allclose(jz, np.tile([voltage, -voltage], (len(z), 1)))
            for quantity in (jr, div, poisson):
                np.testing.assert_allclose(quantity, 0.0, atol=1e-14)
            metrics = neural.diagnostics(theta)
            np.testing.assert_allclose(metrics["current"], 2*np.pi*0.5**2*voltage, atol=1e-13)
            for name in ("jump", "wall", "variation"):
                np.testing.assert_allclose(metrics[name], 0.0, atol=1e-13)


def test_sloped_wall_flux_and_area_weighted_current():
    # Prescribe phi = -z + a*r^2 and unit concentrations for a diagnostic
    # check. The outward unit normal is (-R',1)/sqrt(1+R'^2).
    a = 0.4
    theta = np.zeros((3, neural.basis(0, 0.0, 0.0).shape[-1], 3))
    theta[:, 1, 0], theta[:, 3, 0] = -1.0, a
    metrics = neural.diagnostics(theta)
    z = np.linspace(0.0, 1.0, 601)
    slope = 0.15*np.pi*np.sin(np.pi*z)
    radius = 0.5 - 0.15*np.cos(np.pi*z)
    normal = (slope + 2*a*radius) / np.hypot(1.0, slope)
    np.testing.assert_allclose(metrics["wall"], np.max(abs(normal)), atol=1e-13, rtol=0)
    # The 120 midpoint samples integrate R(z)^2 exactly for this cosine taper.
    expected = 2 * np.pi * (0.5**2 + 0.15**2/2)
    np.testing.assert_allclose(metrics["current"], expected, atol=1e-13, rtol=0)
