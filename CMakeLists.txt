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
  src/tokenizer.cpp
  src/chat.cpp
  src/qwen_chat.cpp
  src/ink_engine.cu
  src/gguf.cpp
  src/qw_engine.cu
  src/vision.cu
)
target_include_directories(duet_core PUBLIC src)
target_link_libraries(duet_core PUBLIC CUDA::cudart CUDA::cublas :libzstd.so.1 pthread ${CMAKE_DL_LIBS})
set_target_properties(duet_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)
# kernel headers: make every .cu rebuild when any of them changes (nvcc depfiles are not always picked up)
file(GLOB DUET_KERNEL_HEADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/*.h)
set_source_files_properties(src/ink_engine.cu src/qw_engine.cu PROPERTIES OBJECT_DEPENDS "${DUET_KERNEL_HEADERS}")

add_executable(duet src/main.cpp)
target_link_libraries(duet PRIVATE duet_core)

add_executable(duet-server src/server.cpp)
target_link_libraries(duet-server PRIVATE duet_core)

# supervisor: one API port, model workers (duet-server) started on demand, prompt caches kept across switches
find_package(Threads REQUIRED)
add_executable(duet-daemon src/daemon.cpp)
target_link_libraries(duet-daemon PRIVATE Threads::Threads)

add_executable(tok_test tools/tok_test.cpp)
target_link_libraries(tok_test PRIVATE duet_core)

add_executable(qw tools/qw_main.cpp)
target_link_libraries(qw PRIVATE duet_core)

add_executable(vision_test tools/vision_test.cpp)
target_link_libraries(vision_test PRIVATE duet_core)

add_executable(chat_test tools/chat_test.cpp)
target_link_libraries(chat_test PRIVATE duet_core)
