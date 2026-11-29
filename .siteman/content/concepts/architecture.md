---
title: "Architecture"
description: "See how Inferference connects the decode path, router, gates, and experiments."
weight: 1
---

## Own the decode path

The library calls low-level llama.cpp bindings. Its decode loop owns batching, sampling, middleware, grammar constraints, adapter routing, and per-sequence state. This keeps those behaviors available to tests and measurements.

## Keep inventory outside the platform

The platform is model-agnostic. Machine-local inventory names model files, adapters, tokenizers, and devices. Code and suite definitions name roles, not model paths or hardware identities.

## Separate capability from measurement

Capability suites prove that a build carries a feature. Experiments measure a declared quantity across controlled workloads and repetitions. A measurement is not a gate, and a gate is not an experiment.

## Check capability and placement

The ABI gate checks that bindings match the built headers. GPU gates prove device placement separately from answer quality. They check the device address, layer assignment, VRAM change, and GTT change.

## Keep a declared resident set

The router serves only models declared in placement configuration. Requests do not load models. Reconcile checks free VRAM before it loads a model and does not evict another model to make room.

See [serving]({{< relref "guides/serving.md" >}}) for the config flow and [capability suites]({{< relref "guides/capability-suites.md" >}}) for gate behavior.
