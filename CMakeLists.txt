cmake_minimum_required(VERSION 3.22)

# Default GPU targets: Ampere (A100, A10/RTX 30) and Hopper (H100). Override
# with -DCMAKE_CUDA_ARCHITECTURES=... A parent project's setting wins.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;90")
endif()

project(flash_lbfgs VERSION 0.1.0 LANGUAGES CXX CUDA
        DESCRIPTION "L-BFGS on the GPU, for one problem or many in lockstep")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(FLASH_LBFGS_BUILD_TESTS    "Build the test suite (MINPACK-2 and unit tests)" ${PROJECT_IS_TOP_LEVEL})
option(FLASH_LBFGS_BUILD_EXAMPLES "Build the examples"                              ${PROJECT_IS_TOP_LEVEL})
option(FLASH_LBFGS_BUILD_BENCH    "Build the MINPACK-2 benchmark"                   OFF)
option(FLASH_LBFGS_FORTRAN_CHECK
       "Also check the CUDA MINPACK-2 problems against the reference Fortran (needs gfortran; downloads the sources unless MINPACK2_SOURCE_DIR is set)"
       OFF)
option(FLASH_LBFGS_INSTALL "Generate install rules" ${PROJECT_IS_TOP_LEVEL})

find_package(CUDAToolkit 11.0 REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

configure_file(cmake/version.hpp.in
               ${CMAKE_CURRENT_BINARY_DIR}/generated/include/flash_lbfgs/version.hpp @ONLY)

# Every source is .cu, so a consumer that links the library keeps CUDA as its
# linker language (and with it its link line and runtime search path).
add_library(flash_lbfgs
  src/solver.cu
  src/batched.cu
  src/types.cu)
add_library(flash_lbfgs::flash_lbfgs ALIAS flash_lbfgs)

target_include_directories(flash_lbfgs
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(flash_lbfgs PUBLIC cxx_std_17)
target_link_libraries(flash_lbfgs PUBLIC CUDA::cudart CUDA::cublas)
set_target_properties(flash_lbfgs PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_RUNTIME_LIBRARY Shared
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
# Host-side decisions (Armijo test, stall test) are float expressions; keep
# the host compiler from contracting them into FMAs, so they round the same
# whatever -march the consumer builds with. Device code keeps nvcc's default
# (--fmad=true): the kernels' rounding is part of the tested behaviour.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(flash_lbfgs PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
endif()

if(FLASH_LBFGS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(FLASH_LBFGS_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
if(FLASH_LBFGS_BUILD_BENCH)
  add_subdirectory(bench)
endif()

if(FLASH_LBFGS_INSTALL)
  install(TARGETS flash_lbfgs EXPORT flash_lbfgsTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(DIRECTORY include/flash_lbfgs DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/generated/include/flash_lbfgs/version.hpp
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/flash_lbfgs)
  install(EXPORT flash_lbfgsTargets NAMESPACE flash_lbfgs::
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/flash_lbfgs)
  configure_package_config_file(cmake/flash_lbfgsConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/flash_lbfgsConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/flash_lbfgs)
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/flash_lbfgsConfigVersion.cmake
    COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/flash_lbfgsConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/flash_lbfgsConfigVersion.cmake
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/flash_lbfgs)
endif()
