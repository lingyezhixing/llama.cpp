cmake_minimum_required(VERSION 3.22.1)

project(llama_embed_jni C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(LLAMA_SRC "${CMAKE_CURRENT_LIST_DIR}/../../../../../.." ABSOLUTE)
message(STATUS "llama.cpp source: ${LLAMA_SRC}")

set(LLAMA_EMBED_HEXAGON_DIR "" CACHE PATH "Directory with prebuilt libggml-hexagon.so and libggml-htp-v*.so")
set(LLAMA_EMBED_ENABLE_VULKAN ON CACHE BOOL "Build the Vulkan GPU backend")
set(LLAMA_EMBED_ENABLE_HEXAGON ON CACHE BOOL "Use the prebuilt Hexagon NPU backend on arm64-v8a")

# options must be set before add_subdirectory(llama.cpp)
set(BUILD_SHARED_LIBS     ON  CACHE BOOL "" FORCE)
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

if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
else()
    set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
endif()

if (LLAMA_EMBED_ENABLE_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
else()
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
endif()

# Android 15+ devices can use 16 KB page sizes.
add_link_options("-Wl,-z,max-page-size=16384")

add_subdirectory(${LLAMA_SRC} build-llama)

# The NDK ships the Vulkan C headers but not the C++ wrapper (vulkan.hpp).
# Reuse the host Vulkan SDK / system headers when available.
if (LLAMA_EMBED_ENABLE_VULKAN)
    find_path(LE_VULKAN_HPP_INCLUDE_DIR
        NAMES vulkan/vulkan.hpp
        HINTS "$ENV{VULKAN_SDK}/Include"
        NO_CMAKE_FIND_ROOT_PATH
    )
    if (NOT LE_VULKAN_HPP_INCLUDE_DIR)
        message(FATAL_ERROR "vulkan/vulkan.hpp not found; install the Vulkan SDK / Vulkan-Headers")
    endif()
    target_include_directories(ggml-vulkan PRIVATE ${LE_VULKAN_HPP_INCLUDE_DIR})
endif()

# Register the prebuilt Hexagon NPU backend on arm64-v8a. Only the host-side
# libggml-hexagon.so and the DSP skeletons are used from the upstream release package;
# CPU, Vulkan and the ggml base/llama libraries are built from this source tree.
if (LLAMA_EMBED_ENABLE_HEXAGON AND ANDROID_ABI STREQUAL "arm64-v8a")
    if (LLAMA_EMBED_HEXAGON_DIR STREQUAL "")
        message(FATAL_ERROR "LLAMA_EMBED_HEXAGON_DIR is required for arm64-v8a builds")
    endif()
    if (NOT EXISTS "${LLAMA_EMBED_HEXAGON_DIR}/libggml-hexagon.so")
        message(FATAL_ERROR "Missing prebuilt Hexagon library: ${LLAMA_EMBED_HEXAGON_DIR}/libggml-hexagon.so")
    endif()

    add_library(ggml-hexagon-prebuilt SHARED IMPORTED GLOBAL)
    set_target_properties(ggml-hexagon-prebuilt PROPERTIES
        IMPORTED_LOCATION "${LLAMA_EMBED_HEXAGON_DIR}/libggml-hexagon.so"
    )
    target_compile_definitions(ggml PRIVATE GGML_USE_HEXAGON)
    target_link_libraries(ggml PUBLIC ggml-hexagon-prebuilt)
endif()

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
