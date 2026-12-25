cmake_minimum_required(VERSION 3.20)
project(SLIE.cpp VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(slie_core src/gguf.cpp src/weights.cpp src/cpu.cpp src/qwen2.cpp src/sequence.cpp src/sampling.cpp src/parallel.cpp src/quantized.cpp)
find_package(Threads REQUIRED)
target_link_libraries(slie_core PRIVATE Threads::Threads)
set_target_properties(slie_core PROPERTIES OUTPUT_NAME slie)
target_include_directories(slie_core PUBLIC include)
target_compile_features(slie_core PUBLIC cxx_std_20)
add_executable(slie src/main.cpp)
target_link_libraries(slie PRIVATE slie_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  foreach(target slie slie_core)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  endforeach()
endif()
option(SLIE_ACCELERATE "Use Accelerate for batched CPU matrix products and SwiGLU on macOS" ${APPLE})
if(APPLE AND SLIE_ACCELERATE)
  target_compile_definitions(slie_core PRIVATE SLIE_BLAS=1)
  target_link_libraries(slie_core PRIVATE "-framework Accelerate")
endif()

option(SLIE_TEXT "Build native text support using PCRE2" ON)
if(SLIE_TEXT)
  find_path(PCRE_INCLUDE pcre2.h HINTS /opt/homebrew/include REQUIRED)
  find_library(PCRE_LIB pcre2-8 HINTS /opt/homebrew/lib REQUIRED)
  target_sources(slie_core PRIVATE src/tokenizer.cpp src/llama_spm.cpp)
  target_include_directories(slie_core PRIVATE ${PCRE_INCLUDE})
  target_link_libraries(slie_core PRIVATE ${PCRE_LIB})
  target_compile_definitions(slie_core PUBLIC SLIE_TEXT=1)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
  add_executable(check_token_model tests/token_model.cpp)
  target_link_libraries(check_token_model PRIVATE slie_core)
  set(stories_model "${CMAKE_CURRENT_SOURCE_DIR}/runs/pretrained-07/stories15M.gguf")
  if(EXISTS "${stories_model}")
    add_test(NAME stories_token_model COMMAND check_token_model "${stories_model}")
    if(SLIE_TEXT)
      add_test(NAME stories_text COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/stories_text.py
               $<TARGET_FILE:slie> "${stories_model}")
    endif()
  endif()
  add_executable(check_cpu tests/cpu.cpp)
  target_link_libraries(check_cpu PRIVATE slie_core)
  add_test(NAME cpu COMMAND check_cpu)
  add_test(NAME cpu_scalar COMMAND check_cpu)
  set_tests_properties(cpu_scalar PROPERTIES ENVIRONMENT "SLIE_DISABLE_NEON=1")
  add_executable(check_tiles tests/tiles.cpp)
  target_link_libraries(check_tiles PRIVATE slie_core)
  add_test(NAME tiles COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tiles.py $<TARGET_FILE:check_tiles>)
  add_test(NAME tiles_scalar COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tiles.py $<TARGET_FILE:check_tiles>)
  set_tests_properties(tiles_scalar PROPERTIES ENVIRONMENT "SLIE_DISABLE_NEON=1")
  add_test(NAME reader COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/reader.py $<TARGET_FILE:slie>)
  add_test(NAME qwen_layout COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2.py $<TARGET_FILE:slie>)
  set(model ${CMAKE_CURRENT_SOURCE_DIR}/models/qwen.gguf)
  set(reference ${CMAKE_CURRENT_SOURCE_DIR}/.cache/runtime/llama-b13578/libggml-base.dylib)
  if(EXISTS "${model}")
    add_executable(check_cache tests/cache.cpp)
    target_link_libraries(check_cache PRIVATE slie_core)
    add_test(NAME qwen_cache COMMAND check_cache ${model})
    add_executable(check_batch tests/batch.cpp)
    target_link_libraries(check_batch PRIVATE slie_core)
    add_test(NAME qwen_batch COMMAND check_batch ${model})
    add_test(NAME qwen_batch_q8 COMMAND check_batch ${model} --q8)
    add_test(NAME qwen_validate COMMAND slie validate ${model})
  endif()
  if(EXISTS "${model}" AND EXISTS "${reference}")
    if(APPLE)
      add_executable(check_projections tests/projections.cpp)
      target_link_libraries(check_projections PRIVATE slie_core "-framework Accelerate")
      add_test(NAME qwen_projections COMMAND check_projections ${model} ${reference})
    endif()
    add_executable(check_weights tests/weights.cpp)
    target_link_libraries(check_weights PRIVATE slie_core ${CMAKE_DL_LIBS})
    add_test(NAME qwen_weights COMMAND check_weights ${model} ${reference})
    add_test(NAME qwen_reference COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/reference.py $<TARGET_FILE:slie> ${model} ${reference})
  endif()
  add_executable(check_sequence tests/sequence.cpp)
  target_link_libraries(check_sequence PRIVATE slie_core)
  add_test(NAME attention COMMAND check_sequence)
  set(headers ${CMAKE_CURRENT_SOURCE_DIR}/.cache/runtime/include)
  get_filename_component(runtime "${reference}" DIRECTORY)
  if(APPLE AND EXISTS "${headers}/llama.h" AND EXISTS "${runtime}/libllama.dylib" AND EXISTS "${model}")
    if(SLIE_TEXT)
      add_executable(check_tokenizer tests/tokenizer.cpp)
      target_include_directories(check_tokenizer PRIVATE ${headers})
      target_link_libraries(check_tokenizer PRIVATE slie_core ${runtime}/libllama.dylib)
      add_test(NAME qwen_tokenizer COMMAND check_tokenizer ${model})
      if(EXISTS "${stories_model}")
        add_test(NAME stories_tokenizer COMMAND check_tokenizer "${stories_model}")
      endif()
    endif()
    add_executable(llama-baseline benchmarks/llama.cpp)
    target_compile_features(llama-baseline PRIVATE cxx_std_20)
    target_include_directories(llama-baseline PRIVATE ${headers})
    target_link_libraries(llama-baseline PRIVATE ${runtime}/libllama.dylib)
    add_executable(reference_logits EXCLUDE_FROM_ALL tests/reference_logits.cpp)
    target_include_directories(reference_logits PRIVATE ${headers})
    target_link_libraries(reference_logits PRIVATE ${runtime}/libllama.dylib)
    add_executable(check_forward tests/forward.cpp)
    target_include_directories(check_forward PRIVATE ${headers})
    target_link_libraries(check_forward PRIVATE slie_core ${runtime}/libllama.dylib)
    add_test(NAME qwen_forward_q8 COMMAND check_forward ${model})
    add_executable(check_quantized tests/quantized.cpp)
    target_include_directories(check_quantized PRIVATE ${headers})
    target_link_libraries(check_quantized PRIVATE slie_core ${runtime}/libggml-cpu.dylib)
    add_test(NAME qwen_quantized COMMAND check_quantized ${model})
    if(APPLE)
      add_test(NAME qwen_quantized_i8mm COMMAND check_quantized ${model} --require-i8mm)
      set_tests_properties(qwen_quantized_i8mm PROPERTIES
        ENVIRONMENT "SLIE_CPU_I8MM=1" SKIP_RETURN_CODE 77)
    endif()
    set(expanded ${CMAKE_CURRENT_SOURCE_DIR}/.cache/qwen-f32.gguf)
    if(EXISTS "${expanded}")
      add_test(NAME qwen_forward COMMAND check_forward ${model} ${expanded})
      if(SLIE_TEXT AND EXISTS "${runtime}/llama-completion")
        add_test(NAME qwen_generate COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/generation.py
                 $<TARGET_FILE:slie> ${model} ${runtime}/llama-completion ${expanded})
      endif()
    endif()
  endif()
endif()


add_executable(slie-down-bench benchmarks/down.cpp)
target_link_libraries(slie-down-bench PRIVATE slie_core)
add_executable(slie-weight-bench benchmarks/weights.cpp)
target_link_libraries(slie-weight-bench PRIVATE slie_core)
add_executable(slie-cpu-profile benchmarks/cpu_profile.cpp)
target_link_libraries(slie-cpu-profile PRIVATE slie_core)
if(BUILD_TESTING AND EXISTS "${model}")
  add_test(NAME qwen_down_bench COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/down_bench.py $<TARGET_FILE:slie-down-bench> ${model})
  add_test(NAME qwen_cpu_profile COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_profile.py $<TARGET_FILE:slie-cpu-profile> ${model})
endif()
if(SLIE_TEXT)
  add_executable(slie-context-bench benchmarks/context.cpp)
  target_link_libraries(slie-context-bench PRIVATE slie_core)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(slie-context-bench PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  endif()
  if(BUILD_TESTING AND EXISTS "${model}")
    add_test(NAME qwen_context_bench COMMAND ${CMAKE_COMMAND} -E env
      SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/context_bench.py
      $<TARGET_FILE:slie-fit> $<TARGET_FILE:slie-context-bench> ${model})
    set_tests_properties(qwen_context_bench PROPERTIES RUN_SERIAL TRUE TIMEOUT 150)
  endif()
endif()
add_executable(slie-bench benchmarks/cpu.cpp)
target_link_libraries(slie-bench PRIVATE slie_core)
add_executable(slie-decode-bench benchmarks/decode.cpp)
target_link_libraries(slie-decode-bench PRIVATE slie_core)
add_executable(slie-sampling-bench benchmarks/sampling.cpp)
target_link_libraries(slie-sampling-bench PRIVATE slie_core)
add_executable(slie-margin-bench benchmarks/margin.cpp)
target_link_libraries(slie-margin-bench PRIVATE slie_core)

option(SLIE_METAL "Enable Apple Metal backend" ${APPLE})
option(SLIE_OFFLINE_SPARSE "Enable offline CPU-only sparse projection diagnostics" OFF)
if(SLIE_OFFLINE_SPARSE)
  if(SLIE_METAL OR SLIE_CUDA OR SLIE_HIP)
    message(FATAL_ERROR "Sparse probes require a CPU-only build")
  endif()
  target_compile_definitions(slie_core PUBLIC SLIE_OFFLINE_SPARSE=1)
  target_sources(slie_core PRIVATE src/sparse_probe.cpp)
  add_executable(slie-span-trace experiments/span_trace.cpp)
  target_link_libraries(slie-span-trace PRIVATE slie_core)
  if(BUILD_TESTING AND EXISTS "${model}")
    add_executable(check_sparse_probe tests/sparse_probe.cpp)
    target_link_libraries(check_sparse_probe PRIVATE slie_core)
    add_test(NAME qwen_sparse_probe COMMAND check_sparse_probe ${model})
  endif()
endif()
if(SLIE_METAL AND APPLE)
  option(SLIE_METAL_BATCH_PREFIX "Group short public KV copies in one Metal command" OFF)
  option(SLIE_METAL_MIXED_FINAL "Batch 4+ greedy Metal decoders with tiled final prompts" OFF)
  if(SLIE_METAL_MIXED_FINAL)
    target_compile_definitions(slie_core PUBLIC SLIE_METAL_MIXED_FINAL=1)
  endif()
  option(SLIE_METAL_DECODE_PAGE "Experiment with one intermediate Metal page alongside 1-3 decoders" OFF)
  if(SLIE_METAL_DECODE_PAGE)
    target_compile_definitions(slie_core PUBLIC SLIE_METAL_DECODE_PAGE=1)
  endif()
  option(SLIE_METAL_DIRECT_Q5 "Experiment with direct stores for complete Q5_0 prompt tiles" OFF)
  if(SLIE_METAL_DIRECT_Q5)
    target_compile_definitions(slie_core PRIVATE SLIE_METAL_DIRECT_Q5=1)
  endif()
  option(SLIE_METAL_WIDE_SCALAR "Experiment with wider scalar projections at 13-15 positions" OFF)
  if(SLIE_METAL_WIDE_SCALAR)
    target_compile_definitions(slie_core PRIVATE SLIE_METAL_WIDE_SCALAR=1)
  endif()
  enable_language(OBJCXX)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/metal/kernels.metal)
  file(READ src/metal/kernels.metal SLIE_METAL_SOURCE)
  # Keep the embedded literal within the portable C++ limit and preserve
  # line numbers in the runtime Metal compiler's error messages.
  string(REGEX REPLACE "\n[ \t]*//[^\n]*" "\n" SLIE_METAL_SOURCE "${SLIE_METAL_SOURCE}")
  configure_file(src/metal/embedded.hpp.in generated/embedded.hpp @ONLY)
  target_include_directories(slie_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set_property(TARGET slie_core PROPERTY OBJCXX_STANDARD 20)
  target_sources(slie_core PRIVATE src/metal/backend.mm)
  target_compile_options(slie_core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_link_libraries(slie_core PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_definitions(slie_core PUBLIC SLIE_METAL=1)
  if(BUILD_TESTING)
    add_executable(check_metal_tokens tests/metal_tokens.cpp)
    target_link_libraries(check_metal_tokens PRIVATE slie_core)
    if(EXISTS "${stories_model}")
      add_test(NAME stories_metal_tokens COMMAND check_metal_tokens "${stories_model}")
      if(SLIE_TEXT)
        add_test(NAME stories_metal_text COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/stories_text.py
                 $<TARGET_FILE:slie> "${stories_model}" --metal)
        set_tests_properties(stories_metal_text PROPERTIES SKIP_REGULAR_EXPRESSION "Metal device unavailable")
      endif()
      set_tests_properties(stories_metal_tokens PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    endif()
  endif()
  add_executable(slie-prefill-dump EXCLUDE_FROM_ALL tests/metal_prefill_dump.cpp)
  add_executable(slie-debug-down src/debug_down.cpp)
  target_link_libraries(slie-debug-down PRIVATE slie_core)
  add_executable(slie-quantity-copy src/quantity_copy.cpp)
  target_link_libraries(slie-quantity-copy PRIVATE slie_core)
  add_executable(slie-number-trace src/number_trace.cpp)
  target_link_libraries(slie-number-trace PRIVATE slie_core)
  add_executable(slie-relationship-trace src/relationship_trace.cpp)
  target_link_libraries(slie-relationship-trace PRIVATE slie_core)
  add_executable(slie-debug-base src/debug_base.cpp)
  target_link_libraries(slie-debug-base PRIVATE slie_core)
  add_executable(slie-fit-activation src/activation_fit.cpp)
  target_link_libraries(slie-fit-activation PRIVATE slie_core)
  add_executable(slie-phase-f-capture EXCLUDE_FROM_ALL experiments/phase_f_capture.cpp)
  target_link_libraries(slie-phase-f-capture PRIVATE slie_core)
  target_link_libraries(slie-prefill-dump PRIVATE slie_core)
  add_executable(slie-tile-bench EXCLUDE_FROM_ALL benchmarks/metal_tiles.mm)
  target_include_directories(slie-tile-bench PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set_property(TARGET slie-tile-bench PROPERTY OBJCXX_STANDARD 20)
  target_compile_options(slie-tile-bench PRIVATE -fobjc-arc)
  target_link_libraries(slie-tile-bench PRIVATE slie_core "-framework Metal" "-framework Foundation")
  add_executable(slie-prefix-bench EXCLUDE_FROM_ALL benchmarks/metal_prefix.cpp)
  target_link_libraries(slie-prefix-bench PRIVATE slie_core)
  if(SLIE_TEXT)
    add_executable(slie-intent-bench EXCLUDE_FROM_ALL benchmarks/intent.cpp)
    target_link_libraries(slie-intent-bench PRIVATE slie_core)
  endif()
  if(BUILD_TESTING AND EXISTS "${model}")
    add_test(NAME qwen_activation_export COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/activation_fit.py $<TARGET_FILE:slie-fit-activation> $<TARGET_FILE:slie> ${model})
    set_tests_properties(qwen_activation_export PROPERTIES RUN_SERIAL TRUE)
    add_test(NAME qwen_metal_debug_base COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/debug_base.py $<TARGET_FILE:slie-debug-base> ${model})
    set_tests_properties(qwen_metal_debug_base PROPERTIES RUN_SERIAL TRUE)
    add_test(NAME qwen_metal_choice_cli COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_choice_cli.py $<TARGET_FILE:slie> ${model})
    add_executable(check_metal_choices tests/metal_choices.cpp)
    target_link_libraries(check_metal_choices PRIVATE slie_core)
    add_test(NAME qwen_metal_choices COMMAND check_metal_choices ${model})
    set_tests_properties(qwen_metal_choices PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    add_executable(check_metal_mapping tests/metal_mapping.mm)
    set_property(TARGET check_metal_mapping PROPERTY OBJCXX_STANDARD 20)
    target_compile_options(check_metal_mapping PRIVATE -fobjc-arc)
    target_link_libraries(check_metal_mapping PRIVATE slie_core)
    add_test(NAME qwen_metal_mapping COMMAND check_metal_mapping ${model})
    set_tests_properties(qwen_metal_mapping PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    add_executable(check_metal tests/metal.cpp)
    add_executable(check_metal_pool tests/metal_pool.cpp)
    target_link_libraries(check_metal_pool PRIVATE slie_core)
    add_test(NAME qwen_metal_pool COMMAND check_metal_pool ${model})
    add_test(NAME qwen_metal_pool_bf16_kv COMMAND check_metal_pool ${model} bf16)
    set_tests_properties(qwen_metal_pool qwen_metal_pool_bf16_kv PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    target_link_libraries(check_metal PRIVATE slie_core)
    add_test(NAME qwen_metal COMMAND check_metal ${model})
    set_tests_properties(qwen_metal PROPERTIES SKIP_RETURN_CODE 77)
    set(bf16 ${CMAKE_CURRENT_SOURCE_DIR}/.cache/qwen-bf16.gguf)
    if(EXISTS "${bf16}")
      add_test(NAME qwen_metal_pool_bf16 COMMAND check_metal_pool ${bf16})
      set_tests_properties(qwen_metal_pool_bf16 PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
      add_test(NAME qwen_metal_bf16 COMMAND check_metal ${bf16})
      set_tests_properties(qwen_metal_bf16 PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(TEST qwen_generate)
      add_test(NAME qwen_generate_metal COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/generation.py
               $<TARGET_FILE:slie> ${model} ${runtime}/llama-completion ${expanded} --metal)
      set_tests_properties(qwen_generate_metal PROPERTIES SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    endif()
  endif()
endif()

if(SLIE_TEXT)
  set_target_properties(slie_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(slie_engine SHARED src/engine.cpp)
  if(SLIE_METAL AND APPLE AND SLIE_METAL_BATCH_PREFIX)
    target_compile_definitions(slie_engine PRIVATE SLIE_METAL_BATCH_PREFIX=1)
  endif()
  target_link_libraries(slie_engine PRIVATE slie_core)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(slie_engine PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  endif()
endif()
if(SLIE_TEXT AND BUILD_TESTING AND EXISTS "${model}")
  add_executable(check_engine tests/engine.cpp)
  target_include_directories(check_engine PRIVATE include)
  target_compile_features(check_engine PRIVATE cxx_std_20)
  target_link_libraries(check_engine PRIVATE slie_engine)
  add_test(NAME qwen_engine COMMAND check_engine ${model})
  add_test(NAME qwen_cpu_wide COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_wide.py ${model})
  set_tests_properties(qwen_cpu_wide PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
  add_test(NAME qwen_cpu_snapshot COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_snapshot.py ${model})
  set_tests_properties(qwen_cpu_snapshot PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
endif()
if(TEST qwen_engine AND TEST qwen_metal_pool)
  add_executable(check_metal_replica tests/metal_replica.mm)
  target_include_directories(check_metal_replica PRIVATE include)
  set_property(TARGET check_metal_replica PROPERTY OBJCXX_STANDARD 20)
  target_compile_options(check_metal_replica PRIVATE -fobjc-arc)
  target_link_libraries(check_metal_replica PRIVATE slie_engine "-framework Metal" "-framework Foundation")
  add_test(NAME qwen_metal_replica COMMAND check_metal_replica ${model})
  set_tests_properties(qwen_metal_replica PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()
if(TEST qwen_engine AND NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
  # ctypes loads the library in the Python interpreter, which lacks the sanitizer runtime.
  add_test(NAME qwen_serving COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/serving.py ${model} $<TARGET_FILE:slie>)
endif()
if(TEST qwen_serving)
  foreach(backend IN ITEMS cpu metal)
    if(backend STREQUAL "metal" AND NOT TEST qwen_metal_pool)
      continue()
    endif()
    add_test(NAME qwen_${backend}_rolling_retries COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/rolling_retries.py ${model} ${backend})
    set_tests_properties(qwen_${backend}_rolling_retries PROPERTIES RUN_SERIAL TRUE TIMEOUT 180
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    add_test(NAME qwen_${backend}_backfill COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/backfill.py ${model} ${backend})
    set_tests_properties(qwen_${backend}_backfill PROPERTIES RUN_SERIAL TRUE
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    add_test(NAME qwen_${backend}_prefill_budget COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/prefill_budget.py ${model} ${backend})
    set_tests_properties(qwen_${backend}_prefill_budget PROPERTIES RUN_SERIAL TRUE
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endforeach()
endif()
if(TEST qwen_serving AND TEST qwen_metal_pool)
  add_test(NAME qwen_metal_kv_capacity COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/kv_serving.py ${model} $<TARGET_FILE:slie> --metal)
  add_test(NAME qwen_metal_scheduling COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_scheduling.py ${model})
  if(SLIE_METAL_MIXED_FINAL)
    add_test(NAME qwen_metal_mixed_final COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_mixed_final.py --check ${model})
    set_tests_properties(qwen_metal_mixed_final PROPERTIES RUN_SERIAL TRUE
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
  add_test(NAME qwen_metal_tiled_prompts COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_tiled_prompts.py ${model})
  add_test(NAME qwen_metal_wide COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_wide.py ${model})
  set_tests_properties(qwen_metal_wide PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
    SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  add_test(NAME qwen_metal_short_prefix COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_short_prefix.py ${model})
  set_tests_properties(qwen_metal_short_prefix qwen_metal_scheduling qwen_metal_tiled_prompts qwen_metal_kv_capacity PROPERTIES RUN_SERIAL TRUE
    SKIP_REGULAR_EXPRESSION "Metal device unavailable")
endif()
if(TEST stories_text AND TARGET slie_engine AND NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
  foreach(backend cpu metal)
    if(backend STREQUAL "cpu" OR TEST stories_metal_tokens)
      add_test(NAME stories_snapshot_${backend} COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/stories_snapshot.py "${stories_model}" ${backend})
      set_tests_properties(stories_snapshot_${backend} PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
        SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    endif()
  endforeach()
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import aiohttp"
                  RESULT_VARIABLE stories_http OUTPUT_QUIET ERROR_QUIET)
  if(stories_http EQUAL 0)
    foreach(backend cpu metal)
      if(backend STREQUAL "cpu" OR TEST stories_metal_tokens)
        add_test(NAME stories_stream_${backend} COMMAND ${CMAKE_COMMAND} -E env
          SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/tests/stories_stream.py "${stories_model}" $<TARGET_FILE:slie> ${backend})
        set_tests_properties(stories_stream_${backend} PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
          SKIP_REGULAR_EXPRESSION "Metal device unavailable")
      endif()
    endforeach()
  endif()
endif()
if(TEST qwen_serving)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import aiohttp, openai, httpx"
                  RESULT_VARIABLE api_deps OUTPUT_QUIET ERROR_QUIET)
  if(api_deps EQUAL 0)
    add_test(NAME qwen_http_access_cli COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_access_cli.py ${model})
    set_tests_properties(qwen_http_access_cli PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)
    add_test(NAME qwen_http_tenants COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_tenants.py ${model} cpu)
    set_tests_properties(qwen_http_tenants PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
    if(TEST qwen_metal_wide)
      add_test(NAME qwen_http_metal_tenants COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_tenants.py ${model} metal)
      set_tests_properties(qwen_http_metal_tenants PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
        SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    endif()
    foreach(backend cpu metal)
      if(backend STREQUAL "metal" AND NOT TEST qwen_metal_wide)
        continue()
      endif()
      add_test(NAME qwen_http_disconnect_${backend} COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/tenant_disconnect.py ${model} ${backend})
      set_tests_properties(qwen_http_disconnect_${backend} PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
        SKIP_REGULAR_EXPRESSION "Metal device unavailable")
      if(UNIX)
        add_test(NAME qwen_http_reload_${backend} COMMAND ${CMAKE_COMMAND} -E env
          SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 PYTHONPATH=python
          ${Python3_EXECUTABLE} -m experiments.tenant_reload ${backend})
        set_tests_properties(qwen_http_reload_${backend} PROPERTIES RUN_SERIAL TRUE TIMEOUT 180
          WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" SKIP_REGULAR_EXPRESSION "Metal device unavailable")
      endif()
      add_test(NAME qwen_http_restart_${backend} COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 PYTHONPATH=python
        ${Python3_EXECUTABLE} -m experiments.tenant_restart --backend ${backend})
      set_tests_properties(qwen_http_restart_${backend} PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    endforeach()
    add_test(NAME qwen_http_limit COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_limit.py ${model})
    set_tests_properties(qwen_http_limit PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)
    add_test(NAME qwen_http_wide COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_wide.py ${model})
    set_tests_properties(qwen_http_wide PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
    if(TEST qwen_metal_wide)
      add_test(NAME qwen_http_metal_wide COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_wide.py ${model} metal)
      set_tests_properties(qwen_http_metal_wide PROPERTIES RUN_SERIAL TRUE TIMEOUT 180
        SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    endif()
    add_test(NAME qwen_http_cpu_snapshot COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_snapshot.py ${model} --cpu)
    set_tests_properties(qwen_http_cpu_snapshot PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
    add_test(NAME qwen_http COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_api.py ${model} $<TARGET_FILE:slie>)
    if(TEST qwen_metal_pool)
      add_test(NAME qwen_http_metal COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_api.py ${model} $<TARGET_FILE:slie> --metal)
      add_test(NAME qwen_http_metal_bf16_kv COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_api.py ${model} $<TARGET_FILE:slie> --metal --bf16-kv)
      add_test(NAME qwen_http_replicas COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_replicas.py ${model})
      set_tests_properties(qwen_http_metal qwen_http_metal_bf16_kv qwen_http_replicas PROPERTIES RUN_SERIAL TRUE TIMEOUT 210
        SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    endif()
    set_tests_properties(qwen_http PROPERTIES RUN_SERIAL TRUE TIMEOUT 210)
  else()
    message(STATUS "Skipping qwen_http. Install python/requirements-test.txt for SDK coverage.")
  endif()
endif()
if(TEST qwen_engine)
  add_executable(check_kv_format tests/kv_format.cpp)
  target_link_libraries(check_kv_format PRIVATE slie_core)
  add_test(NAME qwen_kv_format COMMAND check_kv_format ${model})
  if(TEST qwen_metal_pool)
    add_test(NAME qwen_metal_kv_drift COMMAND check_kv_format ${model} --metal)
    set_tests_properties(qwen_metal_kv_drift PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  endif()
  add_executable(check_kv_fill tests/kv_fill.cpp)
  target_link_libraries(check_kv_fill PRIVATE slie_core)
  add_test(NAME qwen_kv_fill COMMAND check_kv_fill ${model} 1024)
  add_test(NAME qwen_kv_fill_fp8 COMMAND check_kv_fill ${model} 1024 fp8_e4m3fn)
endif()
if(TEST qwen_serving)
  add_test(NAME qwen_kv_serving COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/kv_serving.py ${model} $<TARGET_FILE:slie>)
endif()
target_sources(slie_core PRIVATE src/loss.cpp)
if(BUILD_TESTING)
  add_executable(check_loss tests/loss.cpp)
  target_link_libraries(check_loss PRIVATE slie_core)
  add_test(NAME loss_gradient COMMAND check_loss)
  if(SLIE_TEXT AND EXISTS "${model}")
    add_test(NAME qwen_score COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/scoring.py
             $<TARGET_FILE:slie> ${model})
  endif()
endif()
target_sources(slie_core PRIVATE src/lora.cpp src/final_down.cpp)
if(BUILD_TESTING)
  add_executable(check_lora tests/lora.cpp)
  target_link_libraries(check_lora PRIVATE slie_core)
  add_test(NAME lora_gradient COMMAND check_lora)
endif()
if(TEST qwen_engine)
  add_executable(check_capture tests/capture.cpp)
  target_link_libraries(check_capture PRIVATE slie_core)
  add_test(NAME qwen_training_capture COMMAND check_capture ${model})
  add_executable(slie-backward-bench benchmarks/backward.cpp)
  target_link_libraries(slie-backward-bench PRIVATE slie_core)
  add_test(NAME qwen_backward COMMAND slie-backward-bench ${model} 1)
  set_tests_properties(qwen_backward PROPERTIES ENVIRONMENT "SLIE_THREADS=4" RUN_SERIAL TRUE)
  add_executable(check_final_down tests/final_down.cpp)
  target_link_libraries(check_final_down PRIVATE slie_core)
  add_test(NAME qwen_final_down COMMAND check_final_down ${model} --check-cycle)
  add_executable(check_qwen_lora tests/qwen_lora.cpp)
  target_link_libraries(check_qwen_lora PRIVATE slie_core)
  add_test(NAME qwen_lora COMMAND check_qwen_lora ${model})
endif()
target_sources(slie_core PRIVATE src/adapter.cpp src/public_prefix.cpp)
if(NOT APPLE)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  target_link_libraries(slie_core PRIVATE OpenSSL::Crypto)
endif()
if(BUILD_TESTING)
  add_executable(check_snapshot_race tests/snapshot_race.cpp)
  target_link_libraries(check_snapshot_race PRIVATE slie_core)
  if(NOT APPLE)
    target_link_libraries(check_snapshot_race PRIVATE OpenSSL::Crypto)
  endif()
  add_test(NAME snapshot_race COMMAND check_snapshot_race)
  add_executable(check_margin tests/margin.cpp)
  target_compile_features(check_margin PRIVATE cxx_std_20)
  add_test(NAME margin_solver COMMAND check_margin)
endif()
add_executable(slie-scale-step src/scale_step.cpp)
target_link_libraries(slie-scale-step PRIVATE slie_core)
add_executable(slie-compact-down src/compact_down.cpp)
target_link_libraries(slie-compact-down PRIVATE slie_core)
add_executable(slie-mix-down src/mix_down.cpp)
target_link_libraries(slie-mix-down PRIVATE slie_core)
add_executable(slie-scale-down src/scale_down.cpp)
target_link_libraries(slie-scale-down PRIVATE slie_core)
add_executable(slie-fit-down src/fit_down.cpp)
target_link_libraries(slie-fit-down PRIVATE slie_core)
add_executable(slie-fit src/fit.cpp)
target_link_libraries(slie-fit PRIVATE slie_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(slie-scale-step PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  target_compile_options(slie-compact-down PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  target_compile_options(slie-mix-down PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  target_compile_options(slie-scale-down PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  target_compile_options(slie-fit-down PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  target_compile_options(slie-fit PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
endif()
if(TEST qwen_engine)
  add_test(NAME qwen_seed_capture COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/seed_capture.py
           $<TARGET_FILE:slie-fit-down> ${model})
  set_tests_properties(qwen_seed_capture PROPERTIES RUN_SERIAL TRUE TIMEOUT 240 ENVIRONMENT "SLIE_THREADS=4")
  add_test(NAME qwen_pair_gap_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/pair_gap_cli.py
           $<TARGET_FILE:slie-fit-down> ${model})
  add_test(NAME qwen_layer_cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/layer_cli.py
           $<TARGET_FILE:slie> ${model})
  add_test(NAME qwen_tokenize_batch COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tokenize_batch.py
           $<TARGET_FILE:slie> ${model})
  add_test(NAME qwen_decision_probe COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/decision_probe.py
           $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  if(TEST qwen_metal_pool)
    add_test(NAME qwen_metal_decision_probe COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/decision_probe.py
             $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} --metal)
    set_tests_properties(qwen_metal_decision_probe PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
  endif()
  add_test(NAME qwen_adapter COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/adapter.py
           $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
endif()
if(BUILD_TESTING AND EXISTS "${model}")
  add_test(NAME qwen_cpu_down_margins COMMAND ${CMAKE_COMMAND} -E env SLIE_THREADS=4
    ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/down_margins.py
    $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model} cpu)
  set_tests_properties(qwen_cpu_down_margins PROPERTIES RUN_SERIAL TRUE TIMEOUT 240 SKIP_RETURN_CODE 77)
  add_executable(check_down_batch tests/down_batch.cpp)
  target_link_libraries(check_down_batch PRIVATE slie_core)
  add_test(NAME qwen_down_batch COMMAND check_down_batch ${model})
  add_executable(check_adapter_batch tests/adapter_batch.cpp)
  target_link_libraries(check_adapter_batch PRIVATE slie_core)
  add_test(NAME qwen_adapter_batch COMMAND check_adapter_batch ${model})
endif()
if(TEST qwen_engine)
  add_executable(check_engine_versions tests/engine_versions.cpp)
  target_link_libraries(check_engine_versions PRIVATE slie_core slie_engine)
  add_test(NAME qwen_engine_versions COMMAND check_engine_versions ${model})
  if(TEST qwen_metal_pool)
    add_executable(check_metal_adapter tests/metal_adapter.cpp)
    target_link_libraries(check_metal_adapter PRIVATE slie_core)
    add_test(NAME qwen_metal_adapter COMMAND check_metal_adapter ${model})
    add_test(NAME qwen_metal_version_pins COMMAND check_engine_versions ${model} --metal)
    set_tests_properties(qwen_metal_adapter qwen_metal_version_pins PROPERTIES RUN_SERIAL TRUE
      SKIP_RETURN_CODE 77 SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
endif()
if(TEST qwen_serving)
  add_test(NAME qwen_repair_rows COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/repair_rows.py
    $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  set_tests_properties(qwen_repair_rows PROPERTIES RUN_SERIAL TRUE TIMEOUT 150)
  add_test(NAME qwen_factor_freeze COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/factor_freeze.py
    $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  set_tests_properties(qwen_factor_freeze PROPERTIES RUN_SERIAL TRUE TIMEOUT 150)
  add_test(NAME qwen_project_step COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/project_step.py
    $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  set_tests_properties(qwen_project_step PROPERTIES RUN_SERIAL TRUE TIMEOUT 150)
  add_test(NAME qwen_scale_step COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/scale_step.py
    $<TARGET_FILE:slie-fit> $<TARGET_FILE:slie-scale-step> ${model})
  set_tests_properties(qwen_scale_step PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)
  add_test(NAME qwen_scale_down COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/scale_down.py
    $<TARGET_FILE:slie-fit-down> $<TARGET_FILE:slie-scale-down> ${model})
  set_tests_properties(qwen_scale_down PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
  add_test(NAME qwen_mix_down COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mix_down.py
    $<TARGET_FILE:slie-fit-down> $<TARGET_FILE:slie-mix-down> ${model})
  set_tests_properties(qwen_mix_down PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
  add_test(NAME qwen_compact_down COMMAND ${CMAKE_COMMAND} -E env
    SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/compact_down.py
    $<TARGET_FILE:slie-fit-down> $<TARGET_FILE:slie-compact-down> ${model})
  set_tests_properties(qwen_compact_down PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
  add_test(NAME qwen_final_down_http COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/final_down_http.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model})
  set_tests_properties(qwen_final_down_http PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
  add_test(NAME qwen_final_down_release COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/final_down_release.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model})
  set_tests_properties(qwen_final_down_release PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
  add_test(NAME qwen_down_prefix COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/down_prefix.py $<TARGET_FILE:slie-fit-down> ${model})
  set_tests_properties(qwen_down_prefix PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
  add_test(NAME qwen_final_down_serving COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/final_down_serving.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model})
  set_tests_properties(qwen_final_down_serving PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
  if(TEST qwen_metal_adapter)
    add_test(NAME qwen_metal_final_down_http COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_THREADS=4 ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/final_down_http.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model} --metal)
    set_tests_properties(qwen_metal_final_down_http PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    add_test(NAME qwen_metal_down_margins COMMAND ${CMAKE_COMMAND} -E env SLIE_THREADS=4
      ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/down_margins.py
      $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model} metal)
    set_tests_properties(qwen_metal_down_margins PROPERTIES RUN_SERIAL TRUE TIMEOUT 240 SKIP_RETURN_CODE 77)
    add_test(NAME qwen_metal_targets COMMAND ${CMAKE_COMMAND} -E env SLIE_THREADS=4
      ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_targets.py
      $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> ${model})
    set_tests_properties(qwen_metal_targets PROPERTIES RUN_SERIAL TRUE TIMEOUT 300 SKIP_RETURN_CODE 77)
    add_test(NAME qwen_metal_prefix_pool COMMAND ${CMAKE_COMMAND} -E env SLIE_THREADS=4
      ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_prefix_pool.py
      $<TARGET_FILE:slie-fit-down> ${model})
    set_tests_properties(qwen_metal_prefix_pool PROPERTIES RUN_SERIAL TRUE TIMEOUT 360 SKIP_RETURN_CODE 77)
    add_test(NAME qwen_extended_down_replay COMMAND ${CMAKE_COMMAND} -E env
      SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/extended_down_replay.py
      $<TARGET_FILE:slie-fit-down> ${model})
    set_tests_properties(qwen_extended_down_replay PROPERTIES RUN_SERIAL TRUE TIMEOUT 240
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    add_test(NAME qwen_metal_down_replay COMMAND ${CMAKE_COMMAND} -E env
      SLIE_THREADS=4 ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_down_replay.py
      $<TARGET_FILE:slie-fit-down> ${model})
    set_tests_properties(qwen_metal_down_replay PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
    add_executable(check_metal_down tests/metal_down.cpp)
    target_link_libraries(check_metal_down PRIVATE slie_core)
    add_test(NAME qwen_metal_final_down COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_final_down.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down>
      ${model} $<TARGET_FILE:slie-merge> $<TARGET_FILE:check_metal_down>)
    set_tests_properties(qwen_metal_final_down PROPERTIES RUN_SERIAL TRUE TIMEOUT 240 SKIP_RETURN_CODE 77)
  endif()
  add_test(NAME qwen_constant_serving COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/constant_serving.py ${model})
  set_tests_properties(qwen_constant_serving PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)
  if(TEST qwen_metal_pool)
    add_test(NAME qwen_metal_constant_serving COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/constant_serving.py ${model} --metal)
    set_tests_properties(qwen_metal_constant_serving PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
  add_test(NAME qwen_bit_intake COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/bit_intake.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  set_tests_properties(qwen_bit_intake PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
  add_test(NAME qwen_deployment COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/deployment.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  set_tests_properties(qwen_deployment PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
  if(TEST qwen_metal_pool)
    add_test(NAME qwen_deployment_metal_capture COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/deployment_metal_capture.py
      $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
    set_tests_properties(qwen_deployment_metal_capture PROPERTIES RUN_SERIAL TRUE TIMEOUT 180
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
endif()
if(TEST qwen_http)
  function(slie_quality_test backend)
    add_test(NAME qwen_quality_${backend} COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/quality_monitor.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} ${backend})
    add_test(NAME qwen_coordinated_${backend} COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/coordinated.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} ${backend})
    set_tests_properties(qwen_quality_${backend} qwen_coordinated_${backend} PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
  endfunction()
  slie_quality_test(cpu)
  if(TARGET check_metal)
    slie_quality_test(metal)
    set_tests_properties(qwen_quality_metal qwen_coordinated_metal PROPERTIES SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
  add_test(NAME qwen_http_versions COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_versions.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model})
  if(TEST qwen_metal_pool)
    add_test(NAME qwen_http_metal_versions COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_versions.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} --metal --bf16-kv)
    add_test(NAME qwen_metal_mixed_rollout COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_versions.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} --metal --mixed)
    add_test(NAME qwen_metal_bounded_rollout COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_versions.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} --metal --mixed --bounded)
    set_tests_properties(qwen_http_metal_versions qwen_metal_mixed_rollout qwen_metal_bounded_rollout PROPERTIES RUN_SERIAL TRUE TIMEOUT 150
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
  set_tests_properties(qwen_http_versions PROPERTIES RUN_SERIAL TRUE TIMEOUT 150)
  foreach(backend IN ITEMS cpu metal)
    if(backend STREQUAL "metal" AND NOT TEST qwen_metal_pool)
      continue()
    endif()
    add_test(NAME qwen_http_${backend}_versions_fp8 COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_versions.py $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit>
      ${model} --${backend} --fp8_e4m3fn-kv)
    set_tests_properties(qwen_http_${backend}_versions_fp8 PROPERTIES RUN_SERIAL TRUE TIMEOUT 150
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endforeach()
endif()
target_sources(slie_core PRIVATE src/merge.cpp)
add_executable(slie-logit-probe EXCLUDE_FROM_ALL experiments/logit_probe.cpp)
target_link_libraries(slie-logit-probe PRIVATE slie_core)
add_executable(slie-attention-weights src/attention_weights.cpp)
target_link_libraries(slie-attention-weights PRIVATE slie_core)
add_executable(slie-merge src/merge_main.cpp)
target_link_libraries(slie-merge PRIVATE slie_core)
if(BUILD_TESTING)
  add_test(NAME analysis_layout COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/analysis_layout.py
           $<TARGET_FILE:slie> $<TARGET_FILE:slie-attention-weights>)
  add_test(NAME ffn_export COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/ffn_export.py
           $<TARGET_FILE:slie-merge>)
  add_test(NAME projection_export COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/projection_export.py
           $<TARGET_FILE:slie-attention-weights>)
  add_test(NAME internal_merge COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/internal_merge.py
           $<TARGET_FILE:slie-attention-weights>)
  add_test(NAME merge_layout COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/merge.py
           $<TARGET_FILE:slie> $<TARGET_FILE:slie-merge>)
  if(SLIE_TEXT)
    add_test(NAME native_projection COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/native_projection.py
             $<TARGET_FILE:slie> $<TARGET_FILE:slie-attention-weights>)
    add_executable(check_export tests/export_compare.cpp)
    target_link_libraries(check_export PRIVATE slie_core)
  endif()
endif()
if(TEST qwen_engine AND NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
  set(export_reference "")
  if(TARGET check_forward AND EXISTS "${reference}" AND EXISTS "${runtime}/llama-completion")
    set(export_reference $<TARGET_FILE:check_forward> ${reference} ${runtime}/llama-completion)
  endif()
  add_test(NAME qwen_export COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/export.py
    $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> $<TARGET_FILE:slie-merge>
    $<TARGET_FILE:check_export> ${model} ${export_reference})
  add_test(NAME qwen_down_export COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/export.py
    --final-down $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit-down> $<TARGET_FILE:slie-merge>
    $<TARGET_FILE:check_export> ${model} ${export_reference})
  set_tests_properties(qwen_export qwen_down_export PROPERTIES RUN_SERIAL TRUE TIMEOUT 900 LABELS "large")
endif()

if(TEST qwen_deployment AND (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
  add_test(NAME qwen_operator_release COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/operator_release.py ${model} $<TARGET_FILE_DIR:slie>)
  set_tests_properties(qwen_operator_release PROPERTIES RUN_SERIAL TRUE TIMEOUT 600)
endif()

foreach(storage IN ITEMS int8 int4 fp8_e4m3fn)
  if(TEST qwen_metal_pool)
    add_test(NAME qwen_metal_pool_${storage} COMMAND check_metal_pool ${model} ${storage})
    set_tests_properties(qwen_metal_pool_${storage} PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  endif()
  if(TEST qwen_metal_kv_drift)
    add_test(NAME qwen_metal_drift_${storage} COMMAND check_kv_format ${model} --metal ${storage})
    set_tests_properties(qwen_metal_drift_${storage} PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  endif()
  if(TEST qwen_http_metal)
    add_test(NAME qwen_http_metal_${storage} COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_api.py ${model} $<TARGET_FILE:slie> --metal --${storage}-kv)
    set_tests_properties(qwen_http_metal_${storage} PROPERTIES RUN_SERIAL TRUE TIMEOUT 210
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
endforeach()

if(BUILD_TESTING AND SLIE_METAL AND APPLE)
  add_executable(check_metal_codec tests/metal_codec.mm)
  target_include_directories(check_metal_codec PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set_property(TARGET check_metal_codec PROPERTY OBJCXX_STANDARD 20)
  target_compile_options(check_metal_codec PRIVATE -fobjc-arc)
  target_link_libraries(check_metal_codec PRIVATE slie_core "-framework Metal" "-framework Foundation")
  add_test(NAME metal_kv_codec COMMAND check_metal_codec)
  set_tests_properties(metal_kv_codec PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

if(BUILD_TESTING AND SLIE_TEXT AND EXISTS "${model}")
  add_executable(check_token_prefix tests/token_prefix.cpp)
  target_link_libraries(check_token_prefix PRIVATE slie_core)
  add_test(NAME qwen_token_prefix COMMAND check_token_prefix ${model})
endif()

if(BUILD_TESTING AND SLIE_METAL AND APPLE)
  add_executable(check_metal_precision tests/metal_precision.mm)
  target_include_directories(check_metal_precision PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set_property(TARGET check_metal_precision PROPERTY OBJCXX_STANDARD 20)
  target_compile_options(check_metal_precision PRIVATE -fobjc-arc)
  target_link_libraries(check_metal_precision PRIVATE "-framework Metal" "-framework Foundation")
  add_test(NAME metal_precision COMMAND check_metal_precision)
  set_tests_properties(metal_precision PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  add_executable(check_metal_gqa tests/metal_gqa.mm)
  target_include_directories(check_metal_gqa PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set_property(TARGET check_metal_gqa PROPERTY OBJCXX_STANDARD 20)
  target_compile_options(check_metal_gqa PRIVATE -fobjc-arc)
  target_link_libraries(check_metal_gqa PRIVATE "-framework Metal" "-framework Foundation")
  option(SLIE_TEST_METAL_TENSOR "Test Metal 4 cooperative tensor kernels on supported devices" OFF)
  if(SLIE_TEST_METAL_TENSOR)
    set_property(TARGET slie-tile-bench PROPERTY EXCLUDE_FROM_ALL FALSE)
    foreach(precision IN ITEMS fp16 bf16)
      add_test(NAME metal_tensor_${precision} COMMAND check_metal_gqa --${precision})
      set_tests_properties(metal_tensor_${precision} PROPERTIES ENVIRONMENT "SLIE_METAL_TENSOR=1"
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
    endforeach()
  endif()
  add_test(NAME metal_gqa COMMAND check_metal_gqa)
  add_test(NAME metal_gqa_fp16 COMMAND check_metal_gqa --fp16)
  add_test(NAME metal_gqa_bf16 COMMAND check_metal_gqa --bf16)
  set_tests_properties(metal_gqa metal_gqa_fp16 metal_gqa_bf16 PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

if(TEST qwen_metal_pool)
  add_executable(check_metal_tiles tests/metal_tiles.mm)
  target_include_directories(check_metal_tiles PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  set_property(TARGET check_metal_tiles PROPERTY OBJCXX_STANDARD 20)
  target_compile_options(check_metal_tiles PRIVATE -fobjc-arc)
  target_link_libraries(check_metal_tiles PRIVATE slie_core "-framework Metal" "-framework Foundation")
  add_test(NAME qwen_metal_tiles COMMAND check_metal_tiles ${model})
  set_tests_properties(qwen_metal_tiles PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  if(TEST qwen_http_metal)
    add_test(NAME qwen_http_snapshot COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_snapshot.py ${model})
    add_test(NAME qwen_http_short_prefix COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_short_prefix.py ${model})
    set_tests_properties(qwen_http_short_prefix qwen_http_snapshot PROPERTIES RUN_SERIAL TRUE TIMEOUT 120
      SKIP_REGULAR_EXPRESSION "Metal device unavailable")
  endif()
  add_executable(check_metal_snapshot tests/metal_snapshot.cpp)
  target_link_libraries(check_metal_snapshot PRIVATE slie_core)
  add_test(NAME qwen_metal_snapshot COMMAND check_metal_snapshot ${model})
  set_tests_properties(qwen_metal_snapshot PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
  add_executable(check_metal_warmup tests/metal_warmup.cpp)
  target_link_libraries(check_metal_warmup PRIVATE slie_core)
  add_test(NAME qwen_metal_warmup COMMAND check_metal_warmup ${model})
  set_tests_properties(qwen_metal_warmup PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
  add_executable(check_metal_flash tests/metal_flash.cpp)
  target_link_libraries(check_metal_flash PRIVATE slie_core)
  if(SLIE_TEST_METAL_TENSOR AND TEST qwen_metal_scheduling)
    add_test(NAME qwen_metal_gate_snapshot COMMAND ${CMAKE_COMMAND} -E env
      SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_gate_snapshot.py ${model})
    set_tests_properties(qwen_metal_gate_snapshot PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
    foreach(compute IN ITEMS fp32 fp16 bf16)
      set(tensor_enabled 1)
      if(compute STREQUAL "fp32")
        set(tensor_enabled 0)
      endif()
      add_test(NAME qwen_paged_tensor_${compute} COMMAND ${CMAKE_COMMAND} -E env
        SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_METAL_COMPUTE=${compute}
        SLIE_METAL_FLASH=${tensor_enabled} SLIE_METAL_TENSOR=${tensor_enabled}
        SLIE_METAL_MATMUL=${tensor_enabled}
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_paged_tensor.py ${model})
      set_tests_properties(qwen_paged_tensor_${compute} PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
      if(tensor_enabled)
        add_test(NAME qwen_paged_wide_gate_${compute} COMMAND ${CMAKE_COMMAND} -E env
          SLIE_LIBRARY=$<TARGET_FILE:slie_engine> SLIE_METAL_COMPUTE=${compute}
          SLIE_METAL_FLASH=1 SLIE_METAL_TENSOR=1 SLIE_METAL_MATMUL=1 SLIE_METAL_TENSOR_GATE_128=1
          ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/metal_paged_tensor.py ${model})
        set_tests_properties(qwen_paged_wide_gate_${compute} PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
      endif()
    endforeach()
  endif()
  foreach(precision IN ITEMS fp16 bf16)
    if(SLIE_TEST_METAL_TENSOR)
      add_test(NAME qwen_metal_matmul_${precision} COMMAND slie-tile-bench ${model} 256)
      add_test(NAME qwen_metal_wide_gate_${precision} COMMAND check_metal_flash ${model} --batches)
      set_tests_properties(qwen_metal_wide_gate_${precision} PROPERTIES
        ENVIRONMENT "SLIE_METAL_COMPUTE=${precision};SLIE_METAL_TENSOR=1;SLIE_METAL_MATMUL=1;SLIE_METAL_TENSOR_GATE_128=1"
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
      add_test(NAME qwen_metal_matmul_batch_${precision} COMMAND check_metal_flash ${model} --batches)
      set_tests_properties(qwen_metal_matmul_${precision} qwen_metal_matmul_batch_${precision} PROPERTIES
        ENVIRONMENT "SLIE_METAL_COMPUTE=${precision};SLIE_METAL_TENSOR=1;SLIE_METAL_MATMUL=1"
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
      add_test(NAME qwen_metal_tensor_${precision} COMMAND check_metal_flash ${model} --batches)
      set_tests_properties(qwen_metal_tensor_${precision} PROPERTIES ENVIRONMENT "SLIE_METAL_COMPUTE=${precision};SLIE_METAL_TENSOR=1"
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
    endif()
    add_test(NAME qwen_metal_flash_${precision} COMMAND check_metal_flash ${model} --batches)
    set_tests_properties(qwen_metal_flash_${precision} PROPERTIES ENVIRONMENT "SLIE_METAL_COMPUTE=${precision};SLIE_METAL_Q5_128=1"
      SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 180)
  endforeach()
  add_test(NAME qwen_metal_flash COMMAND check_metal_flash ${model})
  set_tests_properties(qwen_metal_flash PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
  add_executable(check_metal_attention tests/metal_attention.cpp)
  target_link_libraries(check_metal_attention PRIVATE slie_core)
  add_test(NAME qwen_metal_attention COMMAND check_metal_attention ${model})
  set_tests_properties(qwen_metal_attention PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

# Separate device targets keep vendor toolchains optional and never select a host fallback.
option(SLIE_CUDA "Build experimental CUDA inference" OFF)
option(SLIE_CUDA_FAST "Use tiled CUDA projections and parallel attention with FP32 accumulation" OFF)
option(SLIE_CUDA_TENSOR "Enable CUDA tensor prefill, fused attention and graph replay (SM80+)" OFF)
option(SLIE_CUDA_PACKED "Use vectorized packed decoding and cuBLAS tensor prefill" OFF)
if(SLIE_CUDA_PACKED)
  set(SLIE_CUDA_TENSOR ON)
endif()
if(SLIE_CUDA_TENSOR)
  set(SLIE_CUDA_FAST ON)
endif()
if(SLIE_CUDA_FAST AND NOT SLIE_CUDA)
  message(FATAL_ERROR "SLIE_CUDA_FAST requires SLIE_CUDA")
endif()
option(SLIE_HIP "Build experimental single-sequence HIP inference" OFF)
if(SLIE_CUDA AND SLIE_HIP)
  message(FATAL_ERROR "Select CUDA or HIP per build directory")
endif()
if(SLIE_CUDA OR SLIE_HIP)
  if(SLIE_CUDA)
    set(device_language CUDA)
    set(device_source src/discrete/sequence.cu)
  else()
    if(CMAKE_VERSION VERSION_LESS 3.21)
      message(FATAL_ERROR "HIP requires CMake 3.21 or newer")
    endif()
    set(device_language HIP)
    set(device_source src/discrete/sequence.hip)
  endif()
  enable_language(${device_language})
  add_library(slie_discrete STATIC ${device_source})
  target_link_libraries(slie_discrete PUBLIC slie_core)
  if(SLIE_CUDA_PACKED)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(slie_discrete PRIVATE CUDA::cublas)
    target_compile_definitions(slie_discrete PRIVATE SLIE_CUDA_PACKED=1)
  endif()
  if(SLIE_CUDA_TENSOR)
    target_compile_definitions(slie_discrete PRIVATE SLIE_CUDA_TENSOR=1)
  endif()
  if(SLIE_CUDA_FAST)
    target_compile_definitions(slie_discrete PRIVATE SLIE_CUDA_FAST=1)
  endif()
  target_compile_definitions(slie_discrete PUBLIC SLIE_${device_language}=1)
  set_target_properties(slie_discrete PROPERTIES ${device_language}_STANDARD 20
    ${device_language}_STANDARD_REQUIRED YES ${device_language}_EXTENSIONS OFF)
  target_link_libraries(slie PRIVATE slie_discrete)
  if(BUILD_TESTING)
    if(SLIE_TEXT)
      add_executable(check_dense_trace tests/dense_trace.cpp)
      target_link_libraries(check_dense_trace PRIVATE slie_discrete)
    endif()
    add_executable(check_discrete tests/discrete.cpp)
    target_link_libraries(check_discrete PRIVATE slie_discrete)
    add_test(NAME discrete_device_formats COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/discrete_formats.py $<TARGET_FILE:check_discrete>)
    if(EXISTS "${model}")
      add_test(NAME qwen_discrete_device COMMAND check_discrete ${model})
      if(SLIE_CUDA_TENSOR)
        add_executable(check_cuda_tensor tests/cuda_tensor.cpp)
        target_link_libraries(check_cuda_tensor PRIVATE slie_discrete)
        add_test(NAME qwen_cuda_tensor_replay COMMAND check_cuda_tensor ${model})
        set_tests_properties(qwen_cuda_tensor_replay PROPERTIES ENVIRONMENT "SLIE_CUDA_TRACE=1")
      endif()
      if(SLIE_TEXT)
        if(SLIE_CUDA_PACKED AND TARGET slie_engine)
          add_test(NAME qwen_cuda_scheduling COMMAND ${CMAKE_COMMAND} -E env
            PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python SLIE_LIBRARY=$<TARGET_FILE:slie_engine>
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_scheduling.py ${model})
        endif()
        string(TOLOWER "${device_language}" device_flag)
        add_test(NAME qwen_discrete_device_cli COMMAND ${Python3_EXECUTABLE}
          ${CMAKE_CURRENT_SOURCE_DIR}/tests/discrete_cli.py $<TARGET_FILE:slie>
          $<TARGET_FILE:slie> $<TARGET_FILE:slie-fit> ${model} ${device_flag})
      endif()
    endif()
  endif()
endif()
if(BUILD_TESTING)
  add_library(discrete_host_verification STATIC src/discrete/host_check.cpp)
  target_link_libraries(discrete_host_verification PUBLIC slie_core)
  add_executable(check_discrete_host tests/discrete.cpp)
  target_link_libraries(check_discrete_host PRIVATE discrete_host_verification)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(discrete_host_verification PRIVATE -Wall -Wextra -Wpedantic -Wconversion)
  endif()
  add_test(NAME discrete_host_formats COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/discrete_formats.py $<TARGET_FILE:check_discrete_host>)
  if(EXISTS "${model}")
    add_test(NAME qwen_discrete_host COMMAND check_discrete_host ${model})
    if(SLIE_TEXT)
      add_executable(check_discrete_cli src/main.cpp)
      target_link_libraries(check_discrete_cli PRIVATE discrete_host_verification)
      target_compile_definitions(check_discrete_cli PRIVATE SLIE_DISCRETE_TEST_CLI=1)
      add_test(NAME qwen_discrete_host_cli COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/discrete_cli.py $<TARGET_FILE:slie>
        $<TARGET_FILE:check_discrete_cli> $<TARGET_FILE:slie-fit> ${model} host-check)
    endif()
  endif()
endif()

function(slie_discrete_pool_test kind library)
  add_executable(check_discrete_pool_${kind} tests/discrete_pool.cpp)
  target_link_libraries(check_discrete_pool_${kind} PRIVATE ${library})
  add_test(NAME discrete_${kind}_pool COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/discrete_formats.py $<TARGET_FILE:check_discrete_pool_${kind}>)
endfunction()
if(BUILD_TESTING)
  slie_discrete_pool_test(host discrete_host_verification)
  if(TARGET slie_discrete)
    slie_discrete_pool_test(device slie_discrete)
  endif()
endif()

if(SLIE_TEXT)
  if(TARGET slie_discrete)
    set_target_properties(slie_discrete PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(slie_engine PRIVATE slie_discrete)
  endif()
  if(BUILD_TESTING)
    set_target_properties(discrete_host_verification PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(discrete_test_engine SHARED src/engine.cpp)
    target_link_libraries(discrete_test_engine PRIVATE discrete_host_verification)
    target_compile_definitions(discrete_test_engine PRIVATE SLIE_DISCRETE_TEST_ENGINE=1)
  endif()
endif()

function(slie_discrete_serving_test kind library backend)
  set(extra)
  if(TEST qwen_http)
    set(extra --http)
  endif()
  add_test(NAME qwen_discrete_${kind}_serving COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:${library}> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/discrete_serving.py $<TARGET_FILE:slie>
    $<TARGET_FILE:slie-fit> ${model} ${backend} ${extra})
  set_tests_properties(qwen_discrete_${kind}_serving PROPERTIES RUN_SERIAL TRUE TIMEOUT 300)
  if(SLIE_CUDA_TENSOR AND backend STREQUAL "cuda")
    set_tests_properties(qwen_discrete_${kind}_serving PROPERTIES ENVIRONMENT "SLIE_TEST_FAIR_CUDA=1")
  endif()
endfunction()
if(TEST qwen_serving)
  slie_discrete_serving_test(host discrete_test_engine host-check)
  if(TARGET slie_discrete)
    slie_discrete_serving_test(device slie_engine ${device_flag})
  endif()
endif()

if(TEST qwen_metal_rolling_retries AND TARGET slie-fit)
  add_test(NAME qwen_metal_private_retry COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/private_retry.py $<TARGET_FILE:slie-fit> ${model})
  set_tests_properties(qwen_metal_private_retry PROPERTIES RUN_SERIAL TRUE TIMEOUT 180
    SKIP_REGULAR_EXPRESSION "Metal device unavailable")
endif()

if(TEST qwen_cpu_rolling_retries AND TARGET slie-fit)
  add_test(NAME qwen_cpu_private_retry COMMAND ${CMAKE_COMMAND} -E env
    SLIE_LIBRARY=$<TARGET_FILE:slie_engine> ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/private_retry.py $<TARGET_FILE:slie-fit> ${model} cpu)
  set_tests_properties(qwen_cpu_private_retry PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)
endif()
