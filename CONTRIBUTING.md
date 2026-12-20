# Contributing to NeuroCardilex

Thanks for your interest in improving NeuroCardilex! Bug reports, ideas and pull requests are all welcome.

## Development setup

```bash
git clone https://github.com/Lexanderous/NeuroCardilex.git
cd NeuroCardilex
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .        # lint
pytest              # unit + integration tests (≈30 s)
```

- Keep pull requests focused: one logical change per PR.
- Add or update tests for any behaviour change.
- If a change affects model results, re-run `neurocardilex train` and update the
  results table in `README.md` and the figures in `docs/images/`.
- Use clear commit messages in the imperative mood (`Add calibration plot`, not `added stuff`).

## Reporting issues

Please use the issue templates and include your OS, Python version, and the full
command/output that reproduces the problem.

## Code of conduct

Be respectful and constructive. Harassment or discrimination of any kind is not tolerated.
