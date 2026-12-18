set(_m5 src/models/mistral5)
add_library(mistral5_kernels STATIC ${_m5}/kernels/ops.cu ${_m5}/kernels/sdsa.cu
  ${_m5}/kernels/streams.cu ${_m5}/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity ${_m5}/kernels/kernels_parity.cpp)
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  granite_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
endif()
add_library(model_mistral5 STATIC ${_m5}/adapter.cpp ${_m5}/pack.cpp ${_m5}/model.cpp
  ${_m5}/session.cpp src/program/tokenizer/pretok_cased.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer engine_session mistral5_kernels kernels core ${_gpu_runtime_target})
