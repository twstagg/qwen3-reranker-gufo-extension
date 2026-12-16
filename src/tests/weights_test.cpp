// Host-only test for weight artifact selection (no GPU, no model files).
//
// Exercises MixedWeights and DescribeWeights in src/config.cpp: a directory
// holding both `model.safetensors` and a `.gguf` file must fail with an error
// naming both files and stating which to remove, and a BF16-only directory
// must be refused (core's reranker serves it). The Q8_0 label comes from
// the file's own GGML type, never a constant. A placeholder GGUF without
// real metadata cannot
// report q8_0 here; the quantized path is exercised on hardware with the
// installed artifact.
#include "src/config.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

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

bool Contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("qwen3_reranker_q8_weights_test_" + std::to_string(std::rand()));
  fs::create_directories(base);

  // Mixed directory: both artifacts present. Must fail, naming both files
  // and stating which to remove.
  {
    const fs::path d = base / "mixed";
    fs::create_directories(d);
    Write(d / "model.safetensors", "x");
    Write(d / kQ8GgufFile, "x");
    std::string err;
    const bool mixed = MixedWeights(d.string(), &err);
    Expect(mixed, "mixed directory is detected");
    if (mixed) {
      Expect(Contains(err, "model.safetensors"),
             "mixed error names model.safetensors");
      Expect(Contains(err, kQ8GgufFile), "mixed error names the gguf filename");
      Expect(Contains(err, "remove"), "mixed error states which file to remove");
      Expect(Contains(err, "ambiguous weights"),
             "mixed error uses the ambiguous-weights precedent");
      std::printf("info  mixed error: %s\n", err.c_str());
    }
    std::string format, artifact, derr;
    Expect(!DescribeWeights(d.string(), &format, &artifact, &derr),
           "mixed directory fails to describe weights");
    if (!derr.empty()) {
      Expect(Contains(derr, "model.safetensors"),
             "weight error names model.safetensors");
      Expect(Contains(derr, kQ8GgufFile),
             "weight error names the gguf filename");
    }
  }

  // BF16-only directory: refused, naming model.safetensors. This
  // extension serves only the Q8_0 GGUF; core serves the BF16 checkpoint.
  {
    const fs::path d = base / "bf16-only";
    fs::create_directories(d);
    Write(d / "model.safetensors", "x");
    std::string format, artifact, err;
    const bool ok = DescribeWeights(d.string(), &format, &artifact, &err);
    Expect(!ok, "bf16-only directory does not describe weights here");
    if (!err.empty()) {
      Expect(Contains(err, "model.safetensors"),
             "bf16 refusal names model.safetensors");
    }
  }

  // GGUF-only placeholder: FindSingleGguf finds it, DescribeWeights refuses
  // without real metadata (needs the file's own tensor type).
  {
    const fs::path d = base / "gguf-only";
    fs::create_directories(d);
    Write(d / kQ8GgufFile, "x");
    std::string found, ferr;
    Expect(FindSingleGguf(d.string(), &found, &ferr),
           "gguf-only directory holds exactly one .gguf file");
    std::string format, artifact, derr;
    Expect(!DescribeWeights(d.string(), &format, &artifact, &derr),
           "placeholder GGUF without metadata does not report a format");
  }

  // Multi-GGUF: still a hard error telling the operator to keep one file.
  {
    const fs::path d = base / "multi-gguf";
    fs::create_directories(d);
    Write(d / "a.gguf", "x");
    Write(d / "b.gguf", "x");
    std::string path, err;
    Expect(!FindSingleGguf(d.string(), &path, &err),
           "multi-gguf directory fails to select one file");
    if (!err.empty()) {
      Expect(Contains(err, "keep one .gguf file"),
             "multi-gguf error keeps the precedent wording");
    }
  }

  // Empty directory: no weights.
  {
    const fs::path d = base / "empty";
    fs::create_directories(d);
    std::string path, err;
    Expect(!FindSingleGguf(d.string(), &path, &err),
           "empty directory fails to select weights");
  }

  fs::remove_all(base);
  std::printf("RESULT weights_test %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
