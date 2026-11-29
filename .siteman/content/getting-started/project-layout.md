---
title: "Project layout"
description: "Find the library, gates, build pipeline, and measurement code."
weight: 3
---

## Main directories

| Path | Purpose |
| --- | --- |
| `src/inferference/` | Decode, batching, cache, grammar, routing, serving, and experiments. |
| `src/inferference/benchkit/` | Measurement harness shipped with the wheel. |
| `bench/` | Workload corpora and benchmark runners. |
| `suites/` | Capability gates for a built runtime. |
| `ci/build/` | llama.cpp build pipeline and Mode A packaging. |
| `ci/gates/` | ABI, GPU lease, and backend tripwires. |
| `ci/runner/` | Rig setup, router launch, lease, and suite execution. |
| `tests/` | Library test suite. |

## Suites and experiments

Suites ask whether a build has a capability. Each suite declares the inventory roles it needs and returns PASS, SKIP, or FAIL.

Experiments measure a quantity with uncertainty. An experiment spec declares fixed factors, a factor under test, workloads, and replication.

Use [capability suites]({{< relref "guides/capability-suites.md" >}}) for gates. Use [experiments]({{< relref "guides/experiments.md" >}}) for measurements.
