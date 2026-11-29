---
title: "Quickstart"
description: "Prepare the environment and choose an install mode."
weight: 1
---

## Prepare the environment

Use Python 3.13 or newer. Install `uv`, then sync the project from its lock file.

```bash
devenv shell
uv sync --all-extras
```

Core installation provides contracts, model readers, and configuration readers. The runtime extra adds the decode path and native dependencies.

## Choose an install mode

Mode B points `LLAMA_CPP_LIB_PATH` at an existing library set. Use it for iteration when the set uses the project ABI anchor.

```bash
export LLAMA_CPP_LIB_PATH=/path/to/llama.cpp/lib
```

Mode A rebuilds llama-cpp-python against the project fork and bundles the library set. Release tags imply Mode A provenance. See [install modes]({{< relref "getting-started/install-modes.md" >}}).

## Declare local model inventory

Copy the example rig file and edit it for the machine. The file stays untracked.

```bash
cp ci/runner/rig-local.example.sh ci/runner/rig-local.sh
$EDITOR ci/runner/rig-local.sh
```

Each role names a model file and its device. A missing file leaves the role undeclared, so a consumer fails with the missing inventory variable.

## Build and check

Run the no-runtime gate for the required CPU-only check.

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run ty check .
uv run python -m pytest -m "not runtime"
```

Read [verification]({{< relref "development/verification.md" >}}) before integrating changes.
