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
    target_compile_options(ragcpu PUBLIC -Wno-unknown-pragmas)
  endif()
endif()

if(MSVC)
  target_compile_options(ragcpu PUBLIC /utf-8)
  target_compile_definitions(ragcpu PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
  if(RAG_NATIVE)
    target_compile_options(ragcpu PUBLIC /arch:AVX2)
  endif()
else()
  target_compile_options(ragcpu PUBLIC -Wall -Wextra)
  if(RAG_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native RAG_HAS_MARCH_NATIVE)
    if(RAG_HAS_MARCH_NATIVE)
      target_compile_options(ragcpu PUBLIC -march=native)
    endif()
  endif()
endif()

foreach(app bf_cpu ivf_cpu)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE ragcpu)
endforeach()
