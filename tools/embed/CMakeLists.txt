find_package(Threads REQUIRED)

set(TARGET llama-embed)
add_library(${TARGET} STATIC
    embed-config.cpp
    embed-engine.cpp
    embed-http.cpp
    embed-internal.h
    embed.h
)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/common
    ${PROJECT_SOURCE_DIR}/tools/server
    ${PROJECT_SOURCE_DIR}/tools/mtmd
)

target_link_libraries(${TARGET} PUBLIC
    server-context
    llama-common
    mtmd
    Threads::Threads
    cpp-httplib
)

target_compile_features(${TARGET} PUBLIC cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# console test harness (desktop)
set(TARGET llama-embed-test)
add_executable(${TARGET} embed-test.cpp)
target_link_libraries(${TARGET} PRIVATE llama-embed)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
