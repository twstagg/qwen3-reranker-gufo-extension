// CPU test: the probe claims the reranker checkpoint and nothing else.
#include "src/probe.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "src/config.hpp"

using namespace gufo::models::qwen3_reranker_q8;

namespace fs = std::filesystem;
namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
void Write(const fs::path& p, const std::string& s) {
  std::ofstream(p, std::ios::binary) << s;
}

const char* kConfig =
    R"({"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669})";

fs::path Make(const fs::path& base, const std::string& name,
              const std::string& config, bool weights,
              const std::string& template_text, bool tokenizer = true) {
  const fs::path d = base / name;
  fs::create_directories(d);
  Write(d / "config.json", config);
  if (weights)
    Write(d / "model.safetensors", "x");
  if (tokenizer)
    Write(d / "tokenizer.json", "{}");
  if (!template_text.empty())
    Write(d / "chat_template.jinja", template_text);
  return d;
}

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_reranker_q8_probe_test_" + std::to_string(std::rand()));
  fs::create_directories(base);
  const std::string tmpl =
      "<|im_start|>system\nJudge whether the Document meets the requirements "
      "...";
  const auto good = Make(base, "model-a", kConfig, true, tmpl);
  Expect(ProbeQwen3Reranker(good.string()), "reranker checkpoint is claimed");
  std::string err;
  Expect(ResolveQwen3Reranker(good.string(), &err),
         "reranker artifacts resolve");

  Expect(!ProbeQwen3Reranker(
             Make(base, "plain-qwen3", kConfig, true, "").string()),
         "a plain Qwen3 language model (no reranker template) is not claimed");
  Expect(!ProbeQwen3Reranker(
             Make(base, "no-weights", kConfig, false, tmpl).string()),
         "missing model.safetensors is not claimed");
  std::string other = kConfig;
  other.replace(other.find("Qwen3ForCausalLM"), 16, "LlamaForCausalLM");
  Expect(!ProbeQwen3Reranker(Make(base, "llama", other, true, tmpl).string()),
         "other architectures are not claimed");
  Expect(!ProbeQwen3Reranker((base / "absent").string()),
         "a missing directory is not claimed");

  std::string big = kConfig;
  big.replace(big.find("1024"), 4, "2560");
  const auto b4 = Make(base, "qwen3-reranker-4b", big, true, tmpl);
  Expect(ProbeQwen3Reranker(b4.string()),
         "a larger Qwen3 reranker is probed as a reranker");
  Expect(!ResolveQwen3Reranker(b4.string(), &err) && !err.empty(),
         "but resolve reports the unsupported shape");
  const auto nt = Make(base, "no-tokenizer", kConfig, true, tmpl, false);
  Expect(!ResolveQwen3Reranker(nt.string(), &err),
         "resolve reports a missing tokenizer.json");

  // A GGUF-only directory without real GGUF metadata is not claimed: the
  // quantized install set carries shape and rerank identity in metadata,
  // which a placeholder file cannot provide. The real GGUF layout is
  // exercised on hardware with the installed model.
  const fs::path q8base = base / "q8-gguf";
  fs::create_directories(q8base);
  Write(q8base / kQ8GgufFile, "x");
  Expect(!ProbeQwen3Reranker(q8base.string()),
         "a placeholder GGUF without metadata is not claimed");

  // Mixed directory: both formats present. Must fail, naming both files.
  const auto mixed = Make(base, "mixed", kConfig, true, tmpl);
  Write(mixed / kQ8GgufFile, "x");
  {
    std::string merr;
    Expect(!ResolveQwen3Reranker(mixed.string(), &merr) &&
               merr.find("model.safetensors") != std::string::npos &&
               merr.find(kQ8GgufFile) != std::string::npos,
           "a mixed directory fails to load naming both weight files");
  }
  {
    std::string format, artifact, derr;
    Expect(!DescribeWeights(mixed.string(), &format, &artifact, &derr) &&
               derr.find("model.safetensors") != std::string::npos &&
               derr.find(kQ8GgufFile) != std::string::npos,
           "a mixed directory reports both files in the weight error");
  }

  // Weight-format log: safetensors reports bf16, GGUF placeholder fails
  // without crashing (needs real metadata for the q8_0 label).
  {
    std::string format, artifact, derr;
    Expect(DescribeWeights(good.string(), &format, &artifact, &derr) &&
               format == "bf16",
           "a safetensors directory reports the bf16 default");
  }
  {
    std::string format, artifact, derr;
    Expect(!DescribeWeights(q8base.string(), &format, &artifact, &derr),
           "a placeholder GGUF without metadata does not report a format");
  }

  fs::remove_all(base);
  std::printf("RESULT probe_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
