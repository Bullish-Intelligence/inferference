---
title: "Run capability suites"
description: "Check whether a build carries a declared capability."
weight: 2
---

## Run one suite

Use the suite runner with a built output directory.

```bash
ci/runner/run-suite.sh --suite <name> --out <build-out-dir>
```

Each suite has a `suite.json` file. It declares its capability probe, tests, and required machine inventory.

## Supply inventory roles

`env.MODEL_ROLE` names a model role. The machine provides its path as `MODEL_<ROLE>`. `env.MODEL_VARS` lists extra paths, such as probe adapters or a tokenizer.

Suites never name a model file. A missing or unreadable inventory path fails the suite and names the variable.

## Read the result

The runner returns PASS, SKIP, or FAIL. A build without the capability returns SKIP. A missing inventory value or failed test returns FAIL.

A GPU suite where every GPU test skips returns SKIP. That result prevents a false PASS from a run that did not test the GPU path.

## Keep suite scope narrow

Use suites to gate build capabilities. Use [experiments]({{< relref "guides/experiments.md" >}}) to compare measured quantities with controlled factors and uncertainty.
