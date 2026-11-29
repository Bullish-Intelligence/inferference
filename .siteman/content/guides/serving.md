---
title: "Serve models"
description: "Declare model inventory and placement, then reconcile the router."
weight: 1
---

## Declare model files

Put one YAML file per model in the config directory's `models/` folder. Each file describes a model. The placement file declares which named models stay resident and which device serves them.

The repository includes examples in [`ci/runner/model.example.yaml`](https://github.com/Bullish-Intelligence/inferference/blob/main/ci/runner/model.example.yaml) and [`ci/runner/placement.example.yaml`](https://github.com/Bullish-Intelligence/inferference/blob/main/ci/runner/placement.example.yaml).

## Check placement

The reconciler compares each model's declared placement with measured free VRAM. If a model does not fit, the reconciler refuses to load it and lists resident models on that card. It does not evict them.

```bash
inferference-reconcile plan
```

## Apply the placement

Run `apply` after you review the plan.

```bash
inferference-reconcile apply
```

Reconcile renders the preset, reloads the router registry, then loads each model that should be resident. It verifies the resulting preset and residency. A failed apply unloads only models changed by that apply.

## Use two ports when balancing replicas

The router port serves management and direct requests. The optional balancer port serves clients that use replica groups. `inferference.resolve_router_url()` returns the balancer URL when the config defines it.

Each replica has a distinct router name and one device placement. A public group name maps to its replica names. Management tools always use the router port.

## Reload from systemd

`systemctl reload inferference-router` runs reconcile as the unit user. A file lock prevents overlapping reloads. A failed reload does not stop the router.

Read [configuration]({{< relref "reference/configuration.md" >}}) for the settings and [commands]({{< relref "reference/commands.md" >}}) for router operations.
