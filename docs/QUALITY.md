# Quality

Two machines are involved, and the claims below keep them separate.

On the development machine no GPU run was performed. There is no
accelerator there, so no served scores, no throughput numbers, and no
BF16-parity gate were measured there. The host gates below are structural
and numerical on the CPU only; a green host run is not a serving pass.

On a separate production host (128 GB AMD Strix Halo, runtime
`gufo-runtime:0.42.0`, this extension at version 0.1.0 from commit
`e4953fa`), the install was observed running. The model load logged
639 MB of weights and, verbatim,
`qwen3-reranker-0.6b weights=q8_0 path=/models/qwen3-reranker-0.6b-q8_0/qwen3-reranker-0.6b-q8_0.gguf device_bytes=633073984`.
A live rerank request returned three documents scored 0.4048238,
0.013343215 and 0.000117279335. That observation shows the Q8 weights
occupy 633073984 device bytes on that host and that the cross-encoder runs
and ranks. It is a single live request, not a quality benchmark. Ranking
quality against the BF16 checkpoint has not been measured on either
machine, and no BF16-parity, throughput, or retrieval benchmark is claimed
here.

## What the host tests prove

- `qwen3_reranker_q8.q8`: the packed Q8_0 helpers in `src/q8.hpp` agree with
  gufo's CPU dequant oracle (`DequantizeQ8_0`, `DotProductQ8_0`) on
  host-quantized rows, geometry matches the GGUF `[cols, rows]` convention,
  and two clearly different input pairs score differently through the shared
  fp16-scale decode and track the BF16 reference order within 0.05. A bf16
  scale misread zeroes every weight and fails this guard.
- `qwen3_reranker_q8.probe`: the probe claims the reranker GGUF shape and
  refuses BF16 safetensors directories (core serves those), plain Qwen3,
  wrong architectures, missing weights, missing tokenizer, unsupported
  shapes, and placeholder GGUFs without metadata.
- `qwen3_reranker_q8.weights`: a mixed directory fails naming both
  `model.safetensors` and the GGUF file with the ambiguous-weights wording;
  a BF16-only directory is refused naming `model.safetensors`; multi-GGUF
  and empty directories fail with the loader texts; the `q8_0`/`f32` labels
  come from the file's own type.
- `qwen3_reranker_q8.install_set`: the single Q8 id resolves to exactly one
  required `--model` component installing only the pinned GGUF, no tokenizer
  component and no `--tokenizer-model` option exist, the lock pins that file
  by name, size and sha256, and the BF16 id is absent by design.

## Not covered

No ranking-quality measurement against the BF16 checkpoint (or any FP32
reference) on real weights, no MTEB or retrieval benchmark, no throughput
measurement, no 4B/8B checkpoints, no long-context set, no
batching-versus-alone or order-independence check, and no Windows run. The
production Strix Halo observation above is one live request and a load log,
not a substitute for any of those. The HIP forward (packed resident Q8_0,
in-kernel decode) was not run on the development machine; it ran on the
production host in the observation above, but no timing or quality gate
was recorded there.
