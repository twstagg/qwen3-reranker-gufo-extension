# Qwen3-Reranker Q8_0 GGUF model extension (out-of-tree).
#
# Host-only: configuration, probe, prompt template and tokenization. No HIP, so
# diagnostics, probes and the host tests work on machines without a GPU.
# External extensions may only include their own directories and Gufo's public
# <gufo/ext/...> headers, and link gufo_ext_runtime and gufo_ext_core (plus
# gufo::qwen_family and gufo_ext_hip for the shared Qwen tokenizer and HIP
# headers); there is deliberately no gufo_core link. The host links ext_core
# for the GGUF reader the GGUF-only install set needs (shape and probe from
# metadata) and qwen_family for the tokenizer the prompt loads from GGUF
# metadata.
gufo_extension_target(
  NAME gufo_qwen3_reranker_q8
  SOURCES
    src/config.cpp
    src/probe.cpp
    src/prompt.cpp
    src/extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
)

# The engine, runner and provider registration (HIP-gated; packed Q8_0
# resident weights decoded in-kernel, tokenizer from GGUF metadata).
gufo_extension_target(
  NAME gufo_qwen3_reranker_q8_hip
  SOURCES
    src/engine.cpp
    src/runner.cpp
    src/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_reranker_q8
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_qwen3_reranker_q8_hip)
  gufo_extension_hip_sources(gufo_qwen3_reranker_q8_hip SOURCES src/hip/kernels.hip)
endif()

gufo_extension_target(
  NAME qwen3_reranker_q8_probe_test
  SOURCES src/tests/probe_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_q8
)

# Host-only test for the Q8_0-packed weight path (no GPU, no model files):
# the packed-format helpers and the host quantizer against gufo's CPU
# dequant oracle, plus the fp16-scale guard. Links the host tier plus the
# oracle/reader libraries like the sibling does.
gufo_extension_target(
  NAME qwen3_reranker_q8_q8_test
  SOURCES src/tests/q8_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_q8 gufo_ext_runtime gufo_ext_core gufo::qwen_family
)

# Host-only test for weight artifact selection (no GPU, no model files):
# the mixed-directory refusal naming both files and the weight-format log.
gufo_extension_target(
  NAME qwen3_reranker_q8_weights_test
  SOURCES src/tests/weights_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_q8
)

# CPU test for the Q8 model id's install set (no GPU, no model files): the
# manifest and lock resolve the qwen3-reranker-0.6b-q8_0 id to the pinned
# GGUF with no model.safetensors and no tokenizer component. Links the host
# tier for the probe; the source directory is compiled in like the test
# goldens are.
gufo_extension_target(
  NAME qwen3_reranker_q8_install_set_test
  SOURCES src/tests/install_set_test.cpp
  LINK_LIBRARIES gufo_qwen3_reranker_q8 gufo_ext_runtime gufo_ext_core
)

if(TARGET qwen3_reranker_q8_install_set_test)
  target_compile_definitions(qwen3_reranker_q8_install_set_test PRIVATE
    QWEN3_RERANKER_Q8_SOURCE_DIR="${GUFO_EXTENSION_BUILD_ROOT}")
endif()

if(TARGET qwen3_reranker_q8_probe_test)
  add_test(NAME qwen3_reranker_q8.probe COMMAND qwen3_reranker_q8_probe_test)
  set_tests_properties(qwen3_reranker_q8.probe PROPERTIES
    LABELS "cpu;qwen3-reranker-q8")
endif()
if(TARGET qwen3_reranker_q8_q8_test)
  add_test(NAME qwen3_reranker_q8.q8 COMMAND qwen3_reranker_q8_q8_test)
  set_tests_properties(qwen3_reranker_q8.q8 PROPERTIES
    LABELS "cpu;qwen3-reranker-q8")
endif()
if(TARGET qwen3_reranker_q8_weights_test)
  add_test(NAME qwen3_reranker_q8.weights COMMAND qwen3_reranker_q8_weights_test)
  set_tests_properties(qwen3_reranker_q8.weights PROPERTIES
    LABELS "cpu;qwen3-reranker-q8")
endif()
if(TARGET qwen3_reranker_q8_install_set_test)
  add_test(NAME qwen3_reranker_q8.install_set
    COMMAND qwen3_reranker_q8_install_set_test)
  set_tests_properties(qwen3_reranker_q8.install_set PROPERTIES
    LABELS "cpu;qwen3-reranker-q8")
endif()

# Source extensions own installation of their additional data and notices.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/qwen3_reranker_q8)
