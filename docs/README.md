# Qwen3-Reranker 0.6B Q8 implementation notes

Developer detail behind the [usage guide](qwen3-reranker-0.6b-q8_0.md).

Supported target: `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` revision
`a02f48bb`, the single-file Q8_0 `qwen3-reranker-0.6b-q8_0.gguf`
(`models.lock.json`). The probe refuses BF16 directories (`config.json`
plus `model.safetensors`): core's reranker probes and serves those, and
this extension serves only the GGUF. It claims a GGUF-only directory whose
metadata carries the qwen3 architecture, the 0.6B shape, 151669 tokens, the
`qwen2` pre-tokenizer label, and the rerank template identity, and a
config-carrying directory whose `config.json` names `Qwen3ForCausalLM`
with the 0.6B shape and whose chat template or README marks it as the
reranker, holding a single GGUF; a plain Qwen3 language model is not
claimed. Resolve refuses any shape other than 28 layers, hidden 1,024,
16 query and 8 KV heads of 128, intermediate 3,072 and tied embeddings,
and refuses BF16 directories naming `model.safetensors`.

This extension needs a Gufo whose rerank capability exists and whose shared
Qwen tokenizer maps the GGUF `qwen2`/`qwen3` pre-tokenizer labels to the Qwen3
split (upstream `fix(qwen): map the qwen2 and qwen3 GGUF pre-tokenizer labels`,
gufo-org/gufo#1970). The extension builds against that Gufo through the public
`gufo::qwen_family` library and the `gufo_ext_runtime`/`gufo_ext_hip`
contracts only.

## Names

Core owns `qwen3_reranker` and `qwen3-reranker`; a duplicate extension name
fails configuration (`cmake/GufoExtension.cmake:134`), a duplicate provider
ID fails configuration (`cmake/GufoExtension.cmake:248`), the same duplicates
throw at runtime (`src/ext/runtime.cpp:27-32`, `45-47`), module install
refuses them (`src/cli/extension/extension.cpp:375-378`,
`src/cli/extension/modules.cpp:88-113`), and shipped/unshipped keys and model
IDs collide (`cmake/GufoExtensionDiscovery.cmake:212`). This extension uses
`qwen3_reranker_q8` / `qwen3-reranker-q8` / `gguf:qwen3_reranker_q8` instead.
The model id stays `qwen3-reranker-0.6b-q8_0`; serve with
`--served-model-name qwen3-reranker-0.6b` so consumers see no change.

## Origin

Model definition follows the in-tree `qwen3_reranker` work that lived on the
engine's `feat/q8-reranker-pr-v2` branch (packed resident Q8_0, fp16
block-scale decode, mixed-format refusal naming both files, weight-format log
from the loaded tensors, single-file GGUF install, tokenizer from GGUF
metadata): same host layout (`config`, `probe`, `prompt`, `extension`,
`provider`, `runner`), same 28-layer Qwen3 backbone, same Q8_0 block layout
and decode formula as `gufo::quant::block_q8_0` and the CPU oracle.

The scale is fp16, not bf16: their exponents overlap in the top bits, so
reading the scale as bf16 collapses true scales of order 1e-4 to 1e-2 toward
1e-27, every linear underflows to zero, and the model returns the same score
for every input. The shared `Q8ScaleToFp32`/`Q8DequantValue` in `src/q8.hpp`
are the single source of truth; the device kernels call them, and the host
test checks them against the oracle, so a wrong scale type fails the test.

## Serving

`src/provider.cpp` registers the rerank provider; on a build without HIP,
`src/extension.cpp` registers probe and resolve only, so `gufo diagnose` and
the host tests work without a GPU.

The runner scores each query-document pair with the model card's prompt. The
Q8 weights stay packed in device memory and are decoded in-kernel, block by
block, into the GEMM staging tile; nothing is expanded to BF16. RMSNorm
weights are converted from the GGUF's F32 to BF16 once at load. A
production observation on a separate 128 GB Strix Halo host (runtime
0.42.0, version 0.1.0 at `e4953fa`) recorded `device_bytes=633073984` and
one live rerank request; see [QUALITY.md](QUALITY.md) for what that does
and does not prove. No GPU run was performed on the development machine.

## Tests

| Target | What it checks |
| --- | --- |
| `qwen3_reranker_q8_probe_test` | Probe and resolve on synthetic directories, including BF16 refusal (CPU, CTest `qwen3_reranker_q8.probe`) |
| `qwen3_reranker_q8_q8_test` | Packed Q8_0 helpers against the CPU oracle, including the fp16-scale guard (CPU, CTest `qwen3_reranker_q8.q8`) |
| `qwen3_reranker_q8_weights_test` | Mixed `model.safetensors` plus `.gguf` fails naming both files, BF16-only is refused (CPU, CTest `qwen3_reranker_q8.weights`) |
| `qwen3_reranker_q8_install_set_test` | The Q8 id resolves to exactly one `--model` component installing only the pinned GGUF, nothing declares `--tokenizer-model`, BF16 absent and refused by design (CPU, CTest `qwen3_reranker_q8.install_set`) |
