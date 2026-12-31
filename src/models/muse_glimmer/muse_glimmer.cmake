set(_mg src/models/muse_glimmer)
add_library(muse_glimmer_kernels STATIC ${_mg}/kernels/attn.cu ${_mg}/kernels/ops.cu ${_mg}/kernels/products.cu ${_mg}/kernels/norm_product.cu
  ${_mg}/kernels/draft.cu ${_mg}/kernels/iq_products.cu ${_mg}/kernels/iq_ops.cu ${_mg}/kernels/iq_apart.cu
  ${_mg}/kernels/vision.cu)
target_include_directories(muse_glimmer_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(muse_glimmer_kernels PUBLIC ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(muse_glimmer_kernels_parity ${_mg}/kernels/kernels_parity.cpp)
  target_include_directories(muse_glimmer_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_kernels_parity PRIVATE muse_glimmer_kernels kernels_infra ${_gpu_runtime_target})
  granite_gpu_test(NAME muse_glimmer_kernels_parity COMMAND muse_glimmer_kernels_parity)
  # Manual only. The receive test needs a copy engine that progresses beside a running graph.
  if(TARGET CUDA::cuda_driver)
    add_executable(muse_glimmer_edit_rx_parity EXCLUDE_FROM_ALL ${_mg}/kernels/edit_rx_parity.cpp)
    target_link_libraries(muse_glimmer_edit_rx_parity PRIVATE muse_glimmer_kernels CUDA::cuda_driver ${_gpu_runtime_target})
    # A blocking CUDA launch can prevent the host polling deadline from running.
    add_custom_target(muse_glimmer_run_edit_rx
      COMMAND timeout --kill-after=2s 12s $<TARGET_FILE:muse_glimmer_edit_rx_parity>
      DEPENDS muse_glimmer_edit_rx_parity VERBATIM)
  endif()
  add_executable(muse_glimmer_iq_parity ${_mg}/kernels/iq_parity.cpp)
  target_include_directories(muse_glimmer_iq_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(muse_glimmer_iq_parity PRIVATE muse_glimmer_kernels ${_gpu_runtime_target})
  granite_gpu_test(NAME muse_glimmer_iq_parity COMMAND muse_glimmer_iq_parity)
  # BasinKV against a cache wholly on the card
  add_executable(muse_glimmer_basinkv_parity ${_mg}/kernels/basinkv_parity.cpp)
  target_include_directories(muse_glimmer_basinkv_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_basinkv_parity PRIVATE muse_glimmer_kernels ${_gpu_runtime_target})
  granite_gpu_test(NAME muse_glimmer_basinkv_parity COMMAND muse_glimmer_basinkv_parity)
  set_tests_properties(muse_glimmer_basinkv_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # Scores a pack against a base of llama.cpp's (docs/precision/muse_glimmer.md)
  add_executable(muse_glimmer_quality ${_mg}/quality.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/program/base_quality.cpp)
  target_include_directories(muse_glimmer_quality PRIVATE ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_quality PRIVATE model_muse_glimmer)
  add_executable(muse_glimmer_vision_test ${_mg}/vision_test.cpp)
  target_include_directories(muse_glimmer_vision_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_vision_test PRIVATE model_muse_glimmer ${_gpu_runtime_target})
  granite_gpu_test(NAME muse_glimmer_vision_test COMMAND muse_glimmer_vision_test)
  add_executable(muse_glimmer_edit_test ${_mg}/edit_test.cpp)
  target_link_libraries(muse_glimmer_edit_test PRIVATE model_muse_glimmer)
  granite_cpu_test(NAME muse_glimmer_edit_test COMMAND muse_glimmer_edit_test)
endif()
add_library(model_muse_glimmer STATIC ${_mg}/adapter.cpp ${_mg}/pack.cpp ${_mg}/model.cpp ${_mg}/session.cpp ${_mg}/edit.cpp
  ${_mg}/dflash2.cpp ${_mg}/vision.cpp)
target_include_directories(model_muse_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_muse_glimmer PUBLIC model tokenizer engine_session muse_glimmer_kernels kernels_infra tiers core vision_core ${_gpu_blas_target}
  ${_gpu_runtime_target})
