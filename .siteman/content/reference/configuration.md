---
title: "Configuration"
description: "Locate the machine inventory and the router placement files."
weight: 2
---

## Machine inventory

`ci/runner/rig-local.sh` is a machine-local file. It declares model roles and paths. Copy it from `rig-local.example.sh`; do not commit machine paths.

Each role exports a `MODEL_<ROLE>` path and a matching `LLAMA_GPU_<ROLE>` device value. A role exists only when the model file is readable.

## Router configuration

The router reads one model description from `models/<name>.yaml` and one resident set from `placement.yaml`. Set `INFERFERENCE_CONFIG_DIR` to the directory that contains both.

The placement file names models and devices. It can also define a `balancer` table with a public group name and replica names.

## Config directory lookup

The reconciler uses `INFERFERENCE_CONFIG_DIR` first. It uses `/etc/inferference` when that directory exists. Otherwise it uses `~/.config/inferference` and warns that a home copy can be stale.

Run `inferference-reconcile config-dir` to print the selected directory. Run `inferference-reconcile preset-ini` to print the preset file path.

## Set a router URL

Management uses `router.host` and `router.port`. Clients use `balancer.host` and `balancer.port` when a balancer exists. The client resolver returns the balancer URL when configured.

See the [example placement file](https://github.com/Bullish-Intelligence/inferference/blob/main/ci/runner/placement.example.yaml).
