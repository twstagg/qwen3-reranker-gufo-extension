// Host-only (no GPU) probing of a model directory.
#pragma once

#include <string>
#include <string_view>

namespace gufo::models::qwen3_reranker_q8 {

// True when `model_root` is a Qwen3-Reranker GGUF directory this model
// runs: either a GGUF-only directory whose metadata carries the shape and
// rerank identity, or a config-carrying directory whose config.json names
// Qwen3ForCausalLM with 0.6B shape, whose reranker chat template
// (chat_template.jinja) or README is present, and which holds a single
// .gguf file. BF16 directories (model.safetensors) are refused: core's
// reranker serves those. A plain Qwen3 language model is not claimed.
bool ProbeQwen3Reranker(std::string_view model_root);

// Checks the artifacts the runner needs; fills *error with the first missing or
// unsupported item.
bool ResolveQwen3Reranker(std::string_view model_root, std::string* error);

}  // namespace gufo::models::qwen3_reranker_q8
