---
title: "Install modes"
description: "Choose between a library swap and a source rebuild."
weight: 2
---

## Mode B: use a library set

Set `LLAMA_CPP_LIB_PATH` to a directory that contains the llama.cpp libraries. Mode B supports iteration only when the library set uses the ABI anchor expected by the installed binding.

```bash
export LLAMA_CPP_LIB_PATH=/path/to/build/lib
```

The anchor is llama.cpp commit `0ab9d6fed`, build `b10233`. The hand-written ctypes declarations in llama-cpp-python 0.3.34 match that header.

## Mode A: rebuild the binding

Mode A builds llama-cpp-python from source against the project fork. The resulting wheel bundles its libraries. Use this provenance for release artifacts.

See [`ci/build/mode-a.md`](https://github.com/Bullish-Intelligence/inferference/blob/main/ci/build/mode-a.md) for the build flow and manifest.

## Avoid ABI mismatch

A struct mismatch can corrupt memory without an error. The cffi bindgen gate compiles against the built headers. Treat a compile failure as ABI drift and stop the build.
