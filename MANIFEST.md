# Reproducibility Package Manifest

## Included in v0.4.0

- `src/`: SG solvers, rectangular and axisymmetric residual PNP models, an independent axisymmetric finite-element reference, controlled fixed-feature approximation, a manufactured tapered-pore diagnostic, supporting surrogates, manufactured fields, and inverse utilities.
- `scripts/`: all benchmark, timing, figure/table regeneration, and release-validation entry points.
- `config/benchmark_cases.json`: evidence classification, exact seeds, geometries, center rules, residual multipliers, sample counts, optimizer limits, timing protocol, and failure thresholds.
- `tests/`: Cartesian flux signs, equilibrium, wall balance, quadrature, manufactured solutions and NumPy compatibility. Axisymmetric checks cover the reference solver, polarity, refinement, cylindrical differential operators, wall flux and integrated current.
- `results/`: compact reviewed CSV/JSON numerical outputs.
- `tables/`: CSV copies used to check the reported tables, including the three `axis_direct_*.csv` files for neural metrics, mesh refinement and current profiles.
- The new paired tables include four `axis_sensitivity_*.csv` files (46 rows) and three `assessment_sensitivity*.csv` files (26 rows).
- `README.md`, `CHANGELOG.md`, `requirements.txt`, `CITATION.cff`, `LICENSE`, `.gitignore`, and GitHub Actions CI.

## Excluded

- Manuscript, response, cover-letter, declaration, and submission-package files.
- Generated figure PDFs/PNGs and derived manuscript-table TeX files; scripts regenerate them.
- Pickled model caches, Python caches, local virtual environments, test caches, private notes, API credentials, and raw literature API responses.

## Release procedure

1. Run `python -m pytest -q` and `python scripts/validate_release.py`.
2. Confirm the clean/marked manuscript values against the committed CSV/JSON outputs.
3. The published tag [v0.4.0](https://github.com/Javad-Alizargar/conservative-dd-neural-pnp-nanopores_Repo/releases/tag/v0.4.0) points to commit `4e2b80394b0faec9701e5367f37640554f96754d`.
4. All 150 files in the [Zenodo v0.4.0 archive](https://doi.org/10.5281/zenodo.25382827) match that tag. Its SHA-256 digest is `9f15970b0c7fcdce97f34399998f54691e7090bfcae452223ef04be39e192ef2`.

The version-independent concept DOI is <https://doi.org/10.5281/zenodo.21253418>. Earlier archives remain immutable.
