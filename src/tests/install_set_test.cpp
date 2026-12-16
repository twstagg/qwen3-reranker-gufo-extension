// CPU test: the Q8 model id's install set (no GPU, no model files).
//
// Reads the repository's own extension.json and models.lock.json, resolves
// the qwen3-reranker-0.6b-q8_0 install set, and asserts the single required
// --model component installs only the pinned GGUF and nothing else: the
// tokenizer comes from the GGUF metadata, so no second component and no
// --tokenizer-model option exist. The BF16 id is intentionally absent: this
// extension carries only the quantized path, and the BF16 checkpoint would
// duplicate core. A BF16 directory on disk is refused by the probe and by
// resolve (core serves it), and the mixed-directory guard names both files.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/config.hpp"
#include "src/probe.hpp"

using namespace gufo::models::qwen3_reranker_q8;

namespace fs = std::filesystem;
namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

const char* kQ8Id = "qwen3-reranker-0.6b-q8_0";
const char* kGgufRepo = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF";
const char* kGgufRevision = "a02f48bb4f057028298c21fa033da2b30d7742d5";
const char* kGgufFile = "qwen3-reranker-0.6b-q8_0.gguf";
const char* kGgufSha256 =
    "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48";
const std::uint64_t kGgufSize = 639153184;

const gufo::json::Value* FindModel(const gufo::json::Value& manifest,
                                   const std::string& id) {
  const auto* models = manifest.find("models");
  if (models == nullptr || !models->is_array())
    return nullptr;
  for (const auto& m : models->items()) {
    if (m.member_str("id") == id)
      return &m;
  }
  return nullptr;
}

bool HasInclude(const gufo::json::Value& component, const std::string& file) {
  const auto* include = component.find("include");
  if (include == nullptr || !include->is_array())
    return false;
  for (const auto& v : include->items()) {
    if (v.is_string() && v.str() == file)
      return true;
  }
  return false;
}

const gufo::json::Value* FindComponent(const gufo::json::Value& model,
                                       const std::string& role) {
  const auto* components = model.find("components");
  if (components == nullptr || !components->is_array())
    return nullptr;
  for (const auto& c : components->items()) {
    if (c.member_str("role") == role)
      return &c;
  }
  return nullptr;
}

bool AnySafetensors(const gufo::json::Value& model) {
  const auto* components = model.find("components");
  if (components == nullptr || !components->is_array())
    return false;
  for (const auto& c : components->items()) {
    if (HasInclude(c, "model.safetensors"))
      return true;
  }
  return false;
}

}  // namespace

int main() {
#ifndef QWEN3_RERANKER_Q8_SOURCE_DIR
#define QWEN3_RERANKER_Q8_SOURCE_DIR "."
#endif
  const std::string root = QWEN3_RERANKER_Q8_SOURCE_DIR;
  const std::string manifest_text = Slurp(root + "/extension.json");
  const std::string lock_text = Slurp(root + "/models.lock.json");
  if (manifest_text.empty() || lock_text.empty()) {
    std::printf("SKIP: extension.json or models.lock.json not found under %s\n",
                root.c_str());
    return 77;
  }
  const auto manifest = gufo::json::parse(manifest_text);
  const auto lock = gufo::json::parse(lock_text);

  // The quantized id exists on the new provider and installs the GGUF.
  const auto* q8 = FindModel(manifest, kQ8Id);
  Expect(q8 != nullptr, "the Q8 model id is declared");
  if (q8 == nullptr) {
    std::printf("RESULT install_set_test FAIL\n");
    return 1;
  }
  Expect(q8->member_str("provider") == "qwen3-reranker-q8",
         "the Q8 id serves through the q8 provider");
  const auto* components = q8->find("components");
  Expect(components != nullptr && components->is_array() &&
             components->size() == 1,
         "the Q8 id has exactly one component");
  const auto* weights = FindComponent(*q8, "weights");
  Expect(weights != nullptr, "the Q8 id has a weights component");
  if (weights != nullptr) {
    const auto* source = weights->find("source");
    const auto* include = weights->find("include");
    Expect(weights->member_str("option") == "--model" &&
               weights->member_str("install") == "required",
           "the Q8 weights install required into the model directory");
    Expect(source != nullptr && source->member_str("hf") == kGgufRepo &&
               source->member_str("revision") == kGgufRevision,
           "the Q8 weights come from the pinned ggml-org revision");
    Expect(HasInclude(*weights, kGgufFile),
           "the Q8 weights install the GGUF file");
    Expect(include != nullptr && include->is_array() && include->size() == 1,
           "the Q8 weights include exactly one file");
  }
  Expect(FindComponent(*q8, "tokenizer") == nullptr,
         "the Q8 id has no tokenizer component (tokenizer from GGUF)");
  // No serve parser declares --tokenizer-model; Install ignores option except
  // for --model, so the string would be inert metadata. It must not appear.
  {
    bool inert_option = false;
    if (components != nullptr && components->is_array()) {
      for (const auto& c : components->items()) {
        if (c.member_str("option") == "--tokenizer-model")
          inert_option = true;
      }
    }
    Expect(!inert_option, "no component uses --tokenizer-model");
  }
  Expect(!AnySafetensors(*q8), "no Q8-id component installs model.safetensors");

  // The lock pins exactly that install set.
  const auto* lock_models = lock.find("models");
  const auto* lock_q8 =
      lock_models != nullptr ? lock_models->find(kQ8Id) : nullptr;
  Expect(lock_q8 != nullptr, "the lock pins the Q8 id");
  if (lock_q8 != nullptr) {
    const auto* lock_weights = lock_q8->find("weights");
    const auto* files =
        lock_weights != nullptr ? lock_weights->find("files") : nullptr;
    bool gguf_pinned = false;
    bool safetensors_locked = false;
    if (files != nullptr && files->is_array()) {
      Expect(files->size() == 1,
             "the locked Q8 install set holds exactly one file");
      for (const auto& f : files->items()) {
        if (f.member_str("path") == kGgufFile &&
            f.member_str("sha256") == kGgufSha256 &&
            static_cast<std::uint64_t>(f.member_size("size")) == kGgufSize)
          gguf_pinned = true;
        if (f.member_str("path") == "model.safetensors")
          safetensors_locked = true;
      }
    }
    Expect(gguf_pinned, "the lock pins the GGUF by name, size and sha256");
    const auto* lock_source =
        lock_weights != nullptr ? lock_weights->find("source") : nullptr;
    Expect(lock_source != nullptr &&
               lock_source->member_str("hf") == kGgufRepo &&
               lock_source->member_str("revision") == kGgufRevision,
           "the lock pins the ggml-org repo and revision");
    Expect(lock_q8->find("tokenizer") == nullptr,
           "the lock holds no tokenizer entry for the Q8 id");
    Expect(!safetensors_locked,
           "the locked Q8 install set holds no model.safetensors");
  }

  // The BF16 id is intentionally absent: this extension carries only the
  // quantized path. The BF16 checkpoint would duplicate core for no benefit.
  Expect(FindModel(manifest, "qwen3-reranker-0.6b") == nullptr,
         "the BF16 id is not declared (q8-only extension)");
  if (lock_models != nullptr) {
    Expect(lock_models->find("qwen3-reranker-0.6b") == nullptr,
           "the lock holds no BF16 entry");
  }

  // The provider and key are the distinct q8 names, not core's.
  const auto* providers = manifest.find("providers");
  bool q8_provider = false;
  bool core_provider = false;
  bool q8_key = false;
  if (providers != nullptr && providers->is_array()) {
    for (const auto& p : providers->items()) {
      if (p.member_str("id") == "qwen3-reranker-q8")
        q8_provider = true;
      if (p.member_str("id") == "qwen3-reranker")
        core_provider = true;
      const auto* keys = p.find("keys");
      if (keys != nullptr && keys->is_array()) {
        for (const auto& k : keys->items()) {
          if (k.is_string() && k.str() == "gguf:qwen3_reranker_q8")
            q8_key = true;
        }
      }
    }
  }
  Expect(q8_provider, "the manifest declares the q8 provider");
  Expect(!core_provider, "the manifest does not claim core's provider id");
  Expect(q8_key, "the provider claims the distinct q8 artifact key");

  // A BF16 directory holding the checkpoint shape is refused by this
  // extension (core serves it). A placeholder GGUF without GGUF metadata
  // is not claimed as Q8.
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_reranker_q8_install_set_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const std::string kConfig =
      R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";
  Write(base / "config.json", kConfig);
  Write(base / "tokenizer.json", "{}");
  Write(base / "chat_template.jinja",
        "<|im_start|>system\nJudge whether the Document meets the "
        "requirements ...");
  Write(base / "model.safetensors", "x");
  Expect(!ProbeQwen3Reranker(base.string()),
         "the BF16 layout is not probed by this extension");
  std::string err;
  Expect(!ResolveQwen3Reranker(base.string(), &err) &&
             err.find("model.safetensors") != std::string::npos,
         "the BF16 layout does not resolve in this extension");
  const fs::path q8base = base.string() + "_q8";
  fs::create_directories(q8base);
  Write(q8base / kGgufFile, "x");
  Expect(!ProbeQwen3Reranker(q8base.string()),
         "a placeholder GGUF without metadata is not claimed");
  fs::remove_all(base);
  fs::remove_all(q8base);

  std::printf("RESULT install_set_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
