cmake_minimum_required(VERSION 3.18)
project(rag_vector_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(RAG_NATIVE "Kompilacja pod instrukcje procesora (AVX2/FMA)" ON)

find_package(OpenMP)

add_library(ragcpu STATIC
  src/common/io.cpp
  src/common/recall.cpp
  src/common/csv.cpp
  src/cpu/bruteforce.cpp
  src/cpu/kmeans.cpp
  src/cpu/ivf.cpp
)
target_include_directories(ragcpu PUBLIC src)

if(OpenMP_CXX_FOUND)
  target_link_libraries(ragcpu PUBLIC OpenMP::OpenMP_CXX)
else()
  message(WARNING "Nie znaleziono OpenMP - kod CPU bedzie jednowatkowy")
  if(NOT MSVC)
    target_compile_options(ragcpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>)
  endif()
endif()

if(MSVC)
  target_compile_options(ragcpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  target_compile_definitions(ragcpu PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
  if(RAG_NATIVE)
    target_compile_options(ragcpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
  endif()
else()
  target_compile_options(ragcpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
  if(RAG_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native RAG_HAS_MARCH_NATIVE)
    if(RAG_HAS_MARCH_NATIVE)
      target_compile_options(ragcpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
  endif()
endif()

foreach(bench bf_cpu ivf_cpu)
  add_executable(${bench} benchmarks/${bench}.cpp)
  target_link_libraries(${bench} PRIVATE ragcpu)
endforeach()

# Czesc GPU (CUDA). Budowana, gdy CMake znajdzie kompilator CUDA.
option(RAG_BUILD_GPU "Buduj czesc CUDA" ON)
include(CheckLanguage)
check_language(CUDA)
if(RAG_BUILD_GPU AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)  # RTX 2060 (Turing)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(raggpu STATIC src/gpu/bruteforce_gpu.cu src/gpu/ivf_gpu.cu)
  target_include_directories(raggpu PUBLIC src)
  target_link_libraries(raggpu PUBLIC CUDA::cudart CUDA::cublas CUDA::curand)
  set_target_properties(raggpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(raggpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  if(MSVC)
    target_compile_options(raggpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  endif()

  foreach(bench bf_gpu ivf_gpu)
    add_executable(${bench} benchmarks/${bench}.cpp)
    target_link_libraries(${bench} PRIVATE ragcpu raggpu)
  endforeach()
else()
  message(STATUS "Czesc GPU nie bedzie budowana (brak kompilatora CUDA albo RAG_BUILD_GPU=OFF)")
endif()
