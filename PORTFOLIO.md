Most inference libraries give you a generate call and hide the rest. Inferference opens the machinery. It is a Python library on a llama.cpp build you control. You can drive, intercept, and measure the decode loop, batching, cache state, grammar, and adapter routing directly, and answer questions about inference by experiment.

## Highlights

- The library owns its decode loop, built on the llama_decode call and the sampler C API instead of a wrapper's generate function.
- Decode middleware lets you add steps to inference and intercept it like a workflow.
- Its own continuous batching runs independently of the llama.cpp server.
- Prefix-cache tools can replay a context tree over live KV state with no prefill.
- One decode step can serve sequences that name different LoRA adapters.

## Who it is for

Researchers and engineers who want to study or change how local inference works, not only call it. Any GGUF model is a candidate. The code needs Python 3.13 and a llama.cpp build of your own.
