---
title: "Python API map"
description: "Find the main Python modules by task."
weight: 3
---

The public package lives under `src/inferference/`. The modules below describe the main areas. Import names can change between releases, so inspect the installed version before relying on an internal symbol.

## Decode and routing

| Module | Purpose |
| --- | --- |
| `decode` | Owned decode loop. |
| `middleware` | Decode middleware composition. |
| `batching` | Continuous and dynamic batching. |
| `grammar` | Grammar-constrained decoding. |
| `seq_routing` | Per-sequence adapter routing. |
| `router` | Low-level model and sequence routing. |

## State and measurement

| Module | Purpose |
| --- | --- |
| `prefix_cache` | Prefix cache and KV-state operations. |
| `experiment` | Experiment spec, preflight, execution, and analysis. |
| `benchkit` | Measurement runners, workloads, and result checks. |
| `telemetry` | Runtime telemetry records. |

## Serving and configuration

| Module | Purpose |
| --- | --- |
| `reconcile` | Router state reconciliation. |
| `reconcile_cli` | Reconcile command line interface. |
| `balancer` | HTTP proxy for replica groups. |
| `placement` | Placement configuration readers. |
| `models` | Model configuration readers. |

Read the [command reference]({{< relref "reference/commands.md" >}}) for executable entry points.
