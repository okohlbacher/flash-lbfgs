# The MINPACK-2 problems, shared by the tests, the examples and the benchmark.
add_library(flash_lbfgs_minpack2 STATIC minpack2/minpack2.cu)
target_include_directories(flash_lbfgs_minpack2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flash_lbfgs_minpack2 PUBLIC CUDA::cudart)
set_target_properties(flash_lbfgs_minpack2 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

function(flash_lbfgs_test name)
  add_executable(${name} ${name}.cu)
  target_link_libraries(${name} PRIVATE flash_lbfgs::flash_lbfgs flash_lbfgs_minpack2 CUDA::cublas)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  set_target_properties(${name} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS gpu)
endfunction()

flash_lbfgs_test(test_solver)
flash_lbfgs_test(test_batched)
flash_lbfgs_test(test_minpack2)
flash_lbfgs_test(test_reference)

if(FLASH_LBFGS_FORTRAN_CHECK)
  enable_language(Fortran)
  set(MINPACK2_SOURCE_DIR "" CACHE PATH
      "Directory holding the MINPACK-2 tprobs Fortran (downloaded when empty)")
  if(NOT MINPACK2_SOURCE_DIR)
    include(FetchContent)
    FetchContent_Declare(minpack2_fortran
      GIT_REPOSITORY https://github.com/jacobwilliams/MINPACK-2.git
      GIT_TAG d70a6a3
      SOURCE_SUBDIR flash-lbfgs-no-add-subdirectory)
    FetchContent_MakeAvailable(minpack2_fortran)
    set(MINPACK2_SOURCE_DIR ${minpack2_fortran_SOURCE_DIR}/tprobs)
  endif()
  set(_f dpjbfg.f dsscfg.f dmsafg.f dmsabc.f dodcfg.f dodcps.f deptfg.f)
  list(TRANSFORM _f PREPEND ${MINPACK2_SOURCE_DIR}/)
  add_library(minpack2_fortran STATIC ${_f})
  target_compile_options(minpack2_fortran PRIVATE -std=legacy -O2)
  flash_lbfgs_test(test_fortran)
  target_link_libraries(test_fortran PRIVATE minpack2_fortran)
  set_target_properties(test_fortran PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(test_fortran PRIVATE gfortran)
endif()
