---
title: "Verification"
description: "Run the project checks and understand the required test gate."
weight: 1
---

## Sync dependencies

Run the devenv shell, then sync the locked project dependencies.

```bash
devenv shell
uv sync --all-extras
```

## Run static checks

Run the lock, lint, format, and type checks.

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run ty check .
```

## Run the required test gate

The required gate excludes tests marked `runtime`. It does not need the native stack or a GPU.

```bash
uv run python -m pytest -m "not runtime"
```

For the runtime suite, sync the runtime extra and run `uv run python -m pytest`. Runtime tests need the native library setup described in the repository guide.

## Use the commit verifier

The maintainers also run checks through Testee. The task table in `devenv.nix` defines those checks. Run `testee verify` when that tool is available in the environment.

## Keep pytest resource use controlled

The default pytest options use xdist. Run `uv run python -m pytest -n 0 tests/test_x.py` for a serial debug run.
