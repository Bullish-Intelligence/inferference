---
title: "Run experiments"
description: "Measure inference behavior with a declarative experiment spec."
weight: 3
---

## Define the measurement

An experiment spec declares the target build, model role, fixed factors, factor under test, workloads, and repetitions. The runner records an outcome and telemetry for each run.

Experiment specs are user data. The repository ships the framework, not a catalog of maintainer experiments.

## Check before a run

Run preflight with the spec path. Preflight checks configuration and device readiness before a workload starts.

```bash
uv run python -m inferference.experiment preflight --help
```

The available options depend on the subcommand. Read its help before you create a spec.

## Run and analyze

Use `run` to execute a spec. Use `analyze` to inspect a stored run. Use `compare` to compare one endpoint across run groups.

```bash
uv run python -m inferference.experiment --help
```

For comparisons across two devices, use the pair commands. Name the router endpoint and device targets explicitly.

## Prove placement

An experiment that claims GPU placement must collect residency evidence. The preflight and run path check the requested card and device details. A throughput result alone does not prove placement.

Record the measured footprint with the run. A placement budget is evidence-based because cache and compute memory vary by model architecture and workload.
