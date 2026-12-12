# Quality

No GPU measurements were made on this machine. There is no accelerator here,
so no served scores, no throughput numbers, and no BF16-parity gate are
claimed. The host gates below are structural and numerical on the CPU only;
a green host run is not a serving pass.

## What the host tests prove

- `qwen3_reranker_q8.q8`: the packed Q8_0 helpers in `src/q8.hpp` agree with
  gufo's CPU dequant oracle (`DequantizeQ8_0`, `DotProductQ8_0`) on
  host-quantized rows, geometry matches the GGUF `[cols, rows]` convention,
  and two clearly different input pairs score differently through the shared
  fp16-scale decode and track the BF16 reference order within 0.05. A bf16
  scale misread zeroes every weight and fails this guard.
- `qwen3_reranker_q8.probe`: the probe claims the reranker checkpoint shape
  and refuses plain Qwen3, wrong architectures, missing weights, missing
  tokenizer, unsupported shapes, and placeholder GGUFs without metadata.
- `qwen3_reranker_q8.weights`: a mixed directory fails naming both
  `model.safetensors` and the GGUF file with the ambiguous-weights wording;
  BF16-only reports `bf16`; multi-GGUF and empty directories fail with the
  loader texts; the `q8_0`/`f32` labels come from the file's own type.
- `qwen3_reranker_q8.install_set`: the single Q8 id resolves to exactly one
  required `--model` component installing only the pinned GGUF, no tokenizer
  component and no `--tokenizer-model` option exist, the lock pins that file
  by name, size and sha256, and the BF16 id is absent by design.

## Not covered

No served rerank scores, no FP32 reference comparison on real weights, no
MTEB or retrieval benchmark, no 4B/8B checkpoints, no device besides the
intended Strix Halo target (untested here), no long-context set, no
batching-versus-alone or order-independence check, and no Windows run. The
HIP forward (packed resident Q8_0, in-kernel decode) is carried in `src/`
for hardware runs but was not built or run here.
