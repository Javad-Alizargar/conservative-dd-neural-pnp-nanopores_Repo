"""Regression checks for NumPy 2 scalar-to-array behavior."""

import numpy as np

from src.random_feature_pnp import FeatureBlock
from src.sg_param_surrogate import ParamBlock


def test_fixed_feature_basis_accepts_one_point_array():
    block = FeatureBlock.create(0.0, 1.0, n_features=4, seed=3)
    basis = block.basis(np.asarray([0.25]))
    derivative = block.basis_x(np.asarray([0.25]))
    assert basis.shape == (1, 6)
    assert derivative.shape == (1, 6)
    assert np.isfinite(basis).all()
    assert np.isfinite(derivative).all()


def test_parametric_basis_broadcasts_scalar_voltage():
    block = ParamBlock.create(0.0, 1.0, n_features=5, seed=4)
    x = np.asarray([0.2, 0.8])
    basis = block.basis(x, 1.5)
    derivative = block.basis_x(x, np.asarray(1.5))
    assert basis.shape == (2, 10)
    assert derivative.shape == (2, 10)
    assert np.isfinite(basis).all()
    assert np.isfinite(derivative).all()
