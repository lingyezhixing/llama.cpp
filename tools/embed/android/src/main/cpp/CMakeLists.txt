cmake_minimum_required(VERSION 3.22.1)

project(llama_embed_jni C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(LLAMA_SRC "${CMAKE_CURRENT_LIST_DIR}/../../../../../.." ABSOLUTE)
message(STATUS "llama.cpp source: ${LLAMA_SRC}")

# options must be set before add_subdirectory(llama.cpp)
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EMBED     ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI        OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS      OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE           OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE        OFF CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_SRC} build-llama)

add_library(llama_embed SHARED
    ../../../../jni/embed_jni.cpp
)

target_include_directories(llama_embed PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../../..
)

find_library(ANDROID_LOG_LIB log)
target_link_libraries(llama_embed PRIVATE
    llama-embed
    ${ANDROID_LOG_LIB}
)

# Android 15+ devices can use 16 KB page sizes.
target_link_options(llama_embed PRIVATE "-Wl,-z,max-page-size=16384")
