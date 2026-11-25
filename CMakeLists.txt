cmake_minimum_required(VERSION 3.24)
project(duet LANGUAGES CXX CUDA)

# duet: a bespoke inference engine for 2x Tesla P100 (sm_60), tensor-parallel across both cards.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 60)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr -Xptxas -warn-spills")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

find_package(CUDAToolkit REQUIRED)

add_library(duet_core STATIC
  src/pack.cpp
  src/ink_engine.cu
)
target_include_directories(duet_core PUBLIC src)
target_link_libraries(duet_core PUBLIC CUDA::cudart :libzstd.so.1 pthread)
set_target_properties(duet_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

add_executable(duet src/main.cpp)
target_link_libraries(duet PRIVATE duet_core)
