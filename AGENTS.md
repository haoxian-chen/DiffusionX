# Repository Guidelines
## Project Structure & Module Organization
`diffusionx/` is the package root. Each algorithm lives in `algorithms/<name>/` with `config.py`/`trainer.py` extending the base dataclass/trainer. Shared runtime pieces (policy, sampler, reward, rollout, engine, callbacks) live in `core/`; dataset helpers in `data/`; configs in `configs/`; and orchestration scripts in `scripts/` (`train.py` for synchronous loops, `launch_async.py` for actor/reward/learner pipelines). Metrics live in `eval/`, `registry.py` tracks algorithm keys, and tests mirror it.

## Build, Test & Development Commands
- `pip install -e ".[dev]"` installs locally with linting, typing, and hook dependencies (run `pre-commit run --all-files` before pushing).
- `python scripts/train.py --algo ddpo --config configs/ddpo.yaml` runs the baseline trainer; swap algorithm/config or inject custom prompt/reward hooks as needed.
- `python scripts/launch_async.py --config configs/async/hero.yaml --max-steps 50` exercises the OpenRLHF-style pipeline quickly.
- `pytest -m "not slow"` keeps iterations quick; focus on a module with `pytest tests/core/test_engine.py -k broadcast` or run unfiltered for coverage.

## Coding Style & Naming Conventions
Stick to 4-space indentation and `black`'s 100-character width. `flake8` and `mypy` (`disallow_untyped_defs`) require full type hints and concise docstrings on public APIs. Use `snake_case`, register trainers with `@register_algo("<slug>")`, and document config defaults plus optional knobs (KL schedules, LoRA ranks, sampler choice) in `config.py`.

## Testing Guidelines
`pytest` is configured in `pytest.ini` with coverage and HTML reports. Mirror the source layout (`tests/algorithms/test_ddpo.py`, `tests/core/test_engine.py`) and tag heavy runs with `@pytest.mark.gpu`, `@pytest.mark.slow`, or `@pytest.mark.integration`. New trainers need gradient-flow unit tests, YAML loader checks, and a one-step smoke run via `scripts/train.py --max-steps 1`.

## Commit & Pull Request Guidelines
Write imperative, scope-tagged commits (`core/engine: broadcast learner weights`). PRs cite the roadmap or implementation-plan item delivered, summarize affected surfaces, and attach validation artifacts (commands, coverage, metrics). Update configs/tests with feature work, flag behavior changes, and tag maintainers for touched subsystems.

## Architecture & Configuration Notes
The roadmap's TRL-style config/trainer split and OpenRLHF actor/reward/learner roles are the baseline. Place new configs in `configs/<algo>.yaml`, inherit from `BaseConfig`, and document critical overrides inline. Load secrets via environment variables consumed by `omegaconf`; keep data paths under `data/` or `eval/`. For async or distributed updates, verify queue backpressure, learner broadcast cadence, and accelerator requirements (Accelerate/DeepSpeed/FSDP) and record expectations in the PR. Extend `eval/metrics.py` when adding new evaluation signals.

## Roadmap Alignment Checklist
- Extend `BaseTrainer`, reuse `core/rollout` buffers, register trainers in `registry.py`, and ship configs/hooks matching the roadmap category (policy-gradient, pairwise, differentiable reward).
- Document actor/reward/learner counts, checkpoint cadence, and warm-start sync when touching async workflows.
