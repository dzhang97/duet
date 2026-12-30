cmake_minimum_required(VERSION 3.24)
project(duet LANGUAGES C CXX CUDA)

# duet: a bespoke inference engine for 2x Tesla P100 (sm_60), tensor-parallel across both cards.
option(DUET_WORKER_ONLY "Build only RTX 3070 Ti (sm_86) disaggregated prefill worker and KV15 tests" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
if(DUET_WORKER_ONLY)
  set(CMAKE_CUDA_ARCHITECTURES 86)
else()
  set(CMAKE_CUDA_ARCHITECTURES 60)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr -Xptxas -warn-spills")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Standalone RTX 3070 Ti (sm_86) disaggregated prefill worker
add_executable(gl-prefill-worker src/gl_prefill_worker.cu src/gguf.cpp)
target_include_directories(gl-prefill-worker PRIVATE src)
target_link_libraries(gl-prefill-worker PRIVATE CUDA::cudart CUDA::cublas Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(gl-prefill-worker PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES 86
  CUDA_SEPARABLE_COMPILATION OFF
)
set_source_files_properties(src/gl_prefill_worker.cu PROPERTIES
  OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/gl_worker_kernels.cuh;${CMAKE_CURRENT_SOURCE_DIR}/src/kv15_codec.h;${CMAKE_CURRENT_SOURCE_DIR}/src/gguf.h"
)

if(NOT DUET_WORKER_ONLY)
add_library(duet_core STATIC
  src/pack.cpp
  src/tokenizer.cpp
  src/chat.cpp
  src/qwen_chat.cpp
  src/glimmer_chat.cpp
  src/ink_engine.cu
  src/gguf.cpp
  src/qw_engine.cu
  src/q4_engine.cu
  src/gl_engine.cu
  src/vision.cu
)
target_include_directories(duet_core PUBLIC src)
target_link_libraries(duet_core PUBLIC CUDA::cudart CUDA::cublas :libzstd.so.1 pthread ${CMAKE_DL_LIBS})
set_target_properties(duet_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)
# kernel headers: make every .cu rebuild when any of them changes (nvcc depfiles are not always picked up)
file(GLOB DUET_KERNEL_HEADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/*.h)
set_source_files_properties(src/ink_engine.cu src/qw_engine.cu src/q4_engine.cu src/gl_engine.cu PROPERTIES OBJECT_DEPENDS "${DUET_KERNEL_HEADERS}")

add_executable(duet src/main.cpp)
target_link_libraries(duet PRIVATE duet_core)

add_executable(duet-server src/server.cpp)
target_link_libraries(duet-server PRIVATE duet_core)

# supervisor: one API port, model workers (duet-server) started on demand, prompt caches kept across switches
find_package(Threads REQUIRED)
# audio codecs for the media daemon: libopus (BSD) and the shine MP3 encoder (LGPL), vendored
set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_PKG_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_CMAKE_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
add_subdirectory(src/third_party/opus EXCLUDE_FROM_ALL)
file(GLOB SHINE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/third_party/shine/src/lib/*.c)
add_library(shine STATIC ${SHINE_SOURCES})
target_include_directories(shine PUBLIC src/third_party/shine/src/lib)
set_target_properties(shine PROPERTIES POSITION_INDEPENDENT_CODE ON C_STANDARD 99)
target_link_libraries(shine PUBLIC m)
add_library(duet_audio STATIC src/audio.cpp)
target_include_directories(duet_audio PUBLIC src)
target_link_libraries(duet_audio PUBLIC opus shine)
add_executable(audio_test tools/audio_test.cpp)
target_link_libraries(audio_test PRIVATE duet_audio)

add_executable(duet-daemon src/daemon.cpp)
target_link_libraries(duet-daemon PRIVATE Threads::Threads duet_audio)

add_executable(tok_test tools/tok_test.cpp)
target_link_libraries(tok_test PRIVATE duet_core)

add_executable(q4 tools/q4_main.cpp)
target_link_libraries(q4 PRIVATE duet_core)

add_executable(gl tools/gl_main.cpp)
target_link_libraries(gl PRIVATE duet_core)

add_executable(qw tools/qw_main.cpp)
target_link_libraries(qw PRIVATE duet_core)

add_executable(vision_test tools/vision_test.cpp)
target_link_libraries(vision_test PRIVATE duet_core)

add_executable(chat_test tools/chat_test.cpp)
target_link_libraries(chat_test PRIVATE duet_core)
endif()

add_executable(kv15_test tools/kv15_test.cpp)
target_link_libraries(kv15_test PRIVATE Threads::Threads)
target_include_directories(kv15_test PRIVATE src)
target_compile_options(kv15_test PRIVATE -fno-devirtualize-speculatively)
