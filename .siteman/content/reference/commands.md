---
title: "Commands"
description: "Find the main commands for reconcile, balancing, experiments, and suites."
weight: 1
---

## Reconcile the router

`inferference-reconcile` accepts `render`, `plan`, `apply`, `status`, `evict`, `config-dir`, and `preset-ini`.

```bash
inferference-reconcile --help
```

Use `plan` to preview a change. Use `apply` to reconcile the router. Use `evict <device>` to unload all models on one device without changing placement.

## Start the replica balancer

Run the module or launcher with a config directory. The `--check` option validates configuration and prints the plan.

```bash
python -m inferference.balancer --help
```

## Run experiments

The experiment module provides `preflight`, `run`, `preflight-pair`, `run-pair`, `analyze-pair`, `analyze`, and `compare`.

```bash
python -m inferference.experiment --help
```

## Run a capability suite

The suite runner accepts a suite name and a build output path.

```bash
ci/runner/run-suite.sh --suite <name> --out <build-out-dir>
```

## Read focused help

Pass `--help` to each command before you use it. Flags vary by subcommand and build profile.
