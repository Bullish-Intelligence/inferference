---
title: "System invariants"
description: "Review the rules that prevent silent ABI drift and device fallback."
weight: 2
---

## Fail closed

A missing capability is a skip or a clear failure. It never passes silently. A GPU run where every GPU test skips returns SKIP.

## Keep the ABI anchor fixed

The ctypes declarations match llama.cpp commit `0ab9d6fed`. A struct change can corrupt memory. The bindgen gate compiles against the built headers on every build.

## Prove device residency

Successful generation does not prove GPU use. A backend can fall back to CPU. On AMD, the driver can place overflow in host memory over PCIe. The gate checks PCI address, layer assignment, VRAM growth, and GTT growth.

## Keep models in VRAM

A model is served from the VRAM of its declared device, or it is not served. Do not treat a log line or buffer size as residency proof.

## Keep serving policy in the router

The YAML files declare the resident set. A request for a model outside that set returns an error. Reconcile overrides manual load state to match the YAML.
