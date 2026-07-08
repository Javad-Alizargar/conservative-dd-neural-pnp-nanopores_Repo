# Conservative Domain-Decomposed Neural Collocation for Stiff Nanopore PNP Transport

This repository contains the reproducibility package for the manuscript:

**Conservative Domain-Decomposed Neural Collocation for Stiff Nanopore PNP Transport**

The package is designed for reviewer inspection and public archival. It contains only the code, configuration, and compact processed outputs needed to verify the reported numerical evidence. It does **not** contain manuscript source files, journal-submitted figures, supplementary PDFs, cover letters, private notes, API keys, raw literature API dumps, or submission-history material.

## Contents

- `src/`: solver, surrogate, reference, and post-processing modules.
- `scripts/`: benchmark and figure/table regeneration scripts.
- `config/benchmark_cases.json`: benchmark definitions, solver settings, and random seeds.
- `results/`: compact processed CSV/JSON outputs used by the regeneration scripts.
- `tables/`: processed CSV summaries used to verify numerical values.

## Environment

Tested with Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Fast Verification

These commands regenerate the central main-manuscript evidence locally. Generated figures are intentionally not stored in this repository until the scripts are run.

```bash
python scripts/run_benchmarks.py
python scripts/make_benchmark_figures.py
python scripts/run_interface_ablation.py
python scripts/make_interface_ablation_figure.py
python scripts/run_statistical_robustness.py
python scripts/make_statistical_robustness_figure.py
python scripts/run_sg_2d_reference.py
python scripts/run_residual_2d_pnp.py
python scripts/make_residual_2d_pnp_figure.py
python scripts/run_residual_stiffness_sweep.py
python scripts/make_residual_stiffness_figure.py
```

## Full Regeneration

The supplementary evidence can be regenerated locally with:

```bash
python scripts/run_reference_fd.py
python scripts/make_reference_fd_figure.py
python scripts/run_sg_rectification.py
python scripts/make_sg_rectification_figure.py
python scripts/run_sg_neural_snapshot.py
python scripts/make_sg_neural_snapshot_figure.py
python scripts/run_sg_param_generalization.py
python scripts/make_sg_param_generalization_figure.py
python scripts/run_inverse_charge.py
python scripts/make_inverse_charge_figure.py
python scripts/run_2d_manufactured.py
python scripts/make_2d_manufactured_figure.py
python scripts/make_sg_2d_reference_figure.py
```

## Reproducibility Target

A reviewer should be able to:

1. inspect all benchmark configurations and random seeds;
2. rerun manufactured, finite-volume, residual-trained, and inverse tests;
3. regenerate all reported figures and tables locally from scripts;
4. verify interface flux jumps, current errors, field errors, and failure-rate diagnostics;
5. compare generated outputs with the processed CSV/JSON files included here.

## Notes

Some residual-trained scripts are intentionally compact research benchmarks, not production solvers. The manuscript claims are limited to the reported parameter ranges and diagnostics. Large exploratory checkpoints and journal-submitted visual files are excluded; scripts regenerate required intermediate and figure files when needed.

## Citation

Before journal submission, archive a tagged GitHub release on Zenodo or Mendeley Data and replace the placeholder DOI in `CITATION.cff` with the assigned DOI.
