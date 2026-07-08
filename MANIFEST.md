# Reproducibility Package Manifest

This repository is intended to accompany the manuscript and support reviewer confidence. It includes the minimum materials needed to inspect, rerun, and regenerate the reported computational results.

## Included

- `src/`: numerical models, neural collocation components, finite-volume references, manufactured solutions, and inverse-charge utilities.
- `scripts/`: runnable benchmark and figure/table regeneration scripts.
- `config/benchmark_cases.json`: benchmark settings and random seeds.
- `results/`: compact processed CSV/JSON outputs used by regeneration scripts.
- `tables/`: processed CSV summaries used to verify numerical values.
- `README.md`: run instructions and expected workflow.
- `requirements.txt`: Python dependencies.
- `CITATION.cff`: citation metadata to update after DOI assignment.
- `LICENSE`: MIT software license.

## Excluded

- Manuscript `.tex`, `.pdf`, cover letter, and submission package files.
- Journal-submitted figures, supplementary PDFs, and manuscript table `.tex` files.
- Private planning notes, review comments, and author-only audit notes.
- API keys or credentials.
- Raw OpenAlex/PubMed API dumps.
- Python cache folders.
- Large exploratory checkpoint files and pickle model caches.

## Deposit Recommendation

Push this folder as the root of a GitHub repository. Then create a tagged release and archive that release on Zenodo to obtain a versioned DOI. The DOI can be inserted in the manuscript's Data and code availability section and in `CITATION.cff`.
