if(NOT TARGET flash_lbfgs_minpack2)
  add_library(flash_lbfgs_minpack2 STATIC ${PROJECT_SOURCE_DIR}/tests/minpack2/minpack2.cu)
  target_include_directories(flash_lbfgs_minpack2 PUBLIC ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(flash_lbfgs_minpack2 PUBLIC CUDA::cudart)
  set_target_properties(flash_lbfgs_minpack2 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(bench_minpack2 bench_minpack2.cu)
target_link_libraries(bench_minpack2 PRIVATE flash_lbfgs::flash_lbfgs flash_lbfgs_minpack2)
set_target_properties(bench_minpack2 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

# flash-lbfgs against the original massivora code in tests/reference/
add_executable(bench_reference bench_reference.cu)
target_include_directories(bench_reference PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(bench_reference PRIVATE flash_lbfgs::flash_lbfgs flash_lbfgs_minpack2 CUDA::cublas)
set_target_properties(bench_reference PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

# flash-lbfgs on massivora's plmDCA objective (real alignments; see bench_plm.cu)
add_executable(bench_plm bench_plm.cu)
target_link_libraries(bench_plm PRIVATE flash_lbfgs::flash_lbfgs CUDA::cublas)
set_target_properties(bench_plm PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
