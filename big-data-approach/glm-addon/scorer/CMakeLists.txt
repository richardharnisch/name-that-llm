# Builds glm_score against a llama.cpp source tree.
#   cmake -S scorer -B build -DLLAMA_DIR=/path/to/llama.cpp [-DGGML_CUDA=ON]
#   cmake --build build -j
cmake_minimum_required(VERSION 3.14)
project(glm_score CXX C)

set(LLAMA_DIR "" CACHE PATH "Path to the llama.cpp source tree")
if(NOT LLAMA_DIR)
    message(FATAL_ERROR "Set -DLLAMA_DIR=/path/to/llama.cpp")
endif()

set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama.cpp)

add_executable(glm_score glm_score.cpp)
target_link_libraries(glm_score PRIVATE llama)
target_compile_features(glm_score PRIVATE cxx_std_17)
