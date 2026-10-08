cmake_minimum_required(VERSION 3.20)

project(kpn_runtime
    VERSION 0.1.0
    DESCRIPTION "CPU dataflow (KPN) runtime for the dfg dialect"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

find_package(Boost 1.74 REQUIRED COMPONENTS fiber context)
find_package(Threads REQUIRED)

add_library(kpn_runtime SHARED src/kpn_runtime.cpp)
add_library(kpn::runtime ALIAS kpn_runtime)

target_include_directories(kpn_runtime
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)

target_link_libraries(kpn_runtime
    PRIVATE Boost::fiber Boost::context Threads::Threads)

set_target_properties(kpn_runtime PROPERTIES
    PUBLIC_HEADER include/kpn_runtime.h
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# The C ABI entry points must survive the hidden-visibility default above.
target_compile_definitions(kpn_runtime PRIVATE KPN_BUILDING_RUNTIME=1)
target_compile_options(kpn_runtime PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-fvisibility=default>)

set_target_properties(kpn_runtime PROPERTIES
    INSTALL_RPATH "$ORIGIN"
    INSTALL_RPATH_USE_LINK_PATH ON)

install(TARGETS kpn_runtime
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION lib
    PUBLIC_HEADER DESTINATION include)