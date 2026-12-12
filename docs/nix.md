# Nix practice

This repository is a Gufo source extension. Its flake is also the engine a
consumer builds a runtime image from: upstream Gufo with this extension
compiled in, exposed as one package.

## The Gufo input tracks main, the lock pins the revision

`inputs.gufo.url` points at the upstream `gufo` repository's default branch,
so the input moves as upstream moves. Reproducibility does not come from the
URL, it comes from `flake.lock`, which pins the exact revision the tree was
resolved against.

Because the input floats, the lock needs advancing on a schedule or it rots.
`.github/workflows/update-gufo-pin.yml` runs weekly and on demand, advances
the lock to current main, and commits it.

## What the flake exports, and why

`packages.default` is `gufo.packages.default.override { extensions = [ self ]; }`.
That override is the supported way to compile a third-party extension into a
Gufo build: extensions are built against Gufo's SDK at image build time, not
installed at run time.

`lib.releaseVersion` and `lib.revision` are re-exported from Gufo for the
image builder, which reads the release version off the engine input.

## The extension must build against a tree without an in-tree copy

A duplicate extension name fails configuration. This extension provides
`qwen3_reranker_q8`, so it must be built against a Gufo revision that does
not already contain an in-tree `qwen3_reranker_q8` model. Upstream main has
no such model, so main is a valid base. Core owns `qwen3_reranker` /
`qwen3-reranker`; this extension deliberately avoids those names (see
[implementation notes](README.md#names)) so a future core reranker and this
quantized extension can coexist in one build without a shipped/unshipped
key or model-ID collision.

The pinned Gufo must carry the rerank capability and gufo-org/gufo#1970;
otherwise the manifest's `rerank` capability is rejected and the GGUF
tokenizer load fails. The current pin does.

## The checks are host-only; the numerical gate runs on hardware

`checks.extension-manifest` validates, on any machine, that the extension
manifest and the model lock parse and carry the fields the build and the
registry depend on: the distinct q8 name, provider, capability, the single
Q8 model id, and the single pinned GGUF file. It needs no GPU.

`checks.extension-probe` compiles the extension's host code against the
pinned Gufo and runs the host tests. It configures Gufo's cpu-test shape
(`BUILD_TESTING=ON`, `ENGINE_ENABLE_HIP=OFF`) with this extension selected
via `GUFO_EXTENSION_DIRS`, builds only the four host test targets, and runs
them through CTest. A Gufo update that breaks the host code fails here.

No GPU gate runs here or in the pin-update workflow. The HIP engine is
carried for hardware runs but was not exercised on this machine (no
accelerator); see [QUALITY.md](QUALITY.md).

## The check tooling's nixpkgs is separate from the engine's

The `nixpkgs` input here provides the host build tooling for the checks. It
is not the nixpkgs the engine builds against; Gufo brings its own pinned
nixpkgs and toolchain for that. The probe check reuses Gufo's prebuilt XRT
from the pinned Gufo (CMake requires it even for host builds) and Gufo's
vendored Rust crates.
