# Qwen3-Reranker 0.6B Q8, gufo extension

A Gufo source extension serving `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`
through `gufo serve rerank`: probe, config, prompt template, packed Q8_0
resident weights with the fp16 block-scale decode, and the mixed-format
guard. New models start as extensions in their own repository; this is that
repository. Usage is in
[docs/qwen3-reranker-0.6b-q8_0.md](docs/qwen3-reranker-0.6b-q8_0.md).

## Maintainer

Tristin Stagg, GitHub [@twstagg](https://github.com/twstagg).

## Supported Gufo revisions

Minimum: a Gufo revision carrying the rerank capability
(`feat(serve): add the rerank capability and gufo serve rerank`) and the
GGUF pre-tokenizer fix
[gufo-org/gufo#1970](https://github.com/gufo-org/gufo/pull/1970)
(`fix(qwen): map the qwen2 and qwen3 GGUF pre-tokenizer labels`), or the
quantized tokenizer load fails. The tokenizer is read from GGUF metadata,
which requires that fix. Pin the exact revision in `flake.lock` and record
it in the release history below when publishing.

This tree pins `720002c86f3f0f0cc9cb66a4ec14517ded5b30b1`, which carries both.

API floor: `>= 0.3.93` (uses the `gufo_ext_runtime`/`gufo_ext_hip` contracts
and the public `gufo::qwen_family` tokenizer library).

## Platforms

- Linux x86-64: full inference, untested on the development machine (no
  accelerator there, see Quality gaps; a production Strix Halo host is
  recorded there).
- Anywhere Gufo builds CPU-only: probes, `gufo diagnose` and the host tests;
  the GPU provider reports itself unavailable with a reason.

## Weight files

`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` at revision
`a02f48bb4f057028298c21fa033da2b30d7742d5`, installed with:

```sh
gufo model install qwen3-reranker-0.6b-q8_0
```

Only the single-file Q8_0 `qwen3-reranker-0.6b-q8_0.gguf` is supported, pinned
in `models.lock.json`. Weights carry their own license (Apache-2.0); they
are never bundled here. Serve with the public name kept stable:

```sh
gufo serve rerank --model qwen3-reranker-0.6b-q8_0 \
  --served-model-name qwen3-reranker-0.6b
```

The BF16 safetensors path is intentionally absent, and the probe refuses
BF16 (`model.safetensors`) directories: it would duplicate core for no
benefit. This extension carries only the quantized id.

## Build

Against a Gufo checkout (or inside `nix develop`):

```sh
cmake --preset cpu-test -DGUFO_EXTENSION_DIRS=/absolute/path/to/qwen3-reranker-gufo-extension
cmake --build --preset cpu-test --target qwen3_reranker_q8_probe_test qwen3_reranker_q8_q8_test qwen3_reranker_q8_weights_test qwen3_reranker_q8_install_set_test --parallel 4
ctest --preset cpu-test -R '^qwen3_reranker_q8\.' --output-on-failure
build/cpu-test/gufo diagnose --section extensions --json
```

A CPU-only build still runs the host tests and reports the GPU provider as
unavailable, with a reason.

## Quality gaps

What was run where, because two machines are involved:

- Development machine (this machine): no GPU run was performed here. There
  is no accelerator here, so no served scores, no throughput, and no
  BF16-parity gate were measured on this machine. The host tests cover the
  packed Q8_0 helpers against the CPU oracle (including the fp16-scale
  guard), the mixed-directory refusal, the BF16 weight-format refusal, and
  the single-file install set. The HIP engine (packed resident Q8_0,
  in-kernel decode) was not exercised on this machine.
- Production host (a separate 128 GB AMD Strix Halo host, runtime
  `gufo-runtime:0.42.0`, this extension at version 0.1.0 from commit
  `e4953fa`): the model load logged 639 MB of weights and, verbatim,
  `qwen3-reranker-0.6b weights=q8_0 path=/models/qwen3-reranker-0.6b-q8_0/qwen3-reranker-0.6b-q8_0.gguf device_bytes=633073984`.
  A live rerank request returned three documents scored 0.4048238,
  0.013343215 and 0.000117279335. That is one live request showing the
  cross-encoder running and ranking, not a quality benchmark. Nobody has
  measured ranking quality against the BF16 checkpoint on either machine,
  and no BF16-parity, throughput, or retrieval benchmark is claimed.

See [docs/QUALITY.md](docs/QUALITY.md).

## Release history

- `0.1.0`: initial revision, updated in place before publication. Built against
  `720002c8`, which carries the rerank capability and gufo-org/gufo#1970. The
  manifest and the docs declare API floor `>= 0.3.93` to match the registry entry.
  The probe and engine refuse BF16 (`model.safetensors`)
  directories, which core's `qwen3_reranker` serves, and the safetensors weight
  loader is gone. Q8-only install set, one GGUF file, tokenizer read from GGUF
  metadata. Host tests pass on CPU on the development machine, where GPU serving
  was not exercised. The production Strix Halo observation above was taken at an
  earlier revision of this same release, and no ranking quality comparison
  against BF16 has been made on either machine.