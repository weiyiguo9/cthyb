cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(ie_trace_kernel_benchmark LANGUAGES CXX)

set(CTHYB_PACKAGE_NAME "triqs_cthyb_ie" CACHE STRING "Installed CTHYB package name")
set_property(CACHE CTHYB_PACKAGE_NAME PROPERTY STRINGS triqs_cthyb_ie triqs_cthyb)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  message(FATAL_ERROR "trace_kernel is a Release benchmark; configure with -DCMAKE_BUILD_TYPE=Release")
endif()

find_package(TRIQS 4.0 REQUIRED)
find_package(${CTHYB_PACKAGE_NAME} CONFIG REQUIRED)

set(CTHYB_TARGET "${CTHYB_PACKAGE_NAME}::${CTHYB_PACKAGE_NAME}_c")
if(NOT TARGET ${CTHYB_TARGET})
  message(FATAL_ERROR "Installed package did not export target ${CTHYB_TARGET}")
endif()

add_executable(trace_kernel trace_kernel.cpp)
target_compile_features(trace_kernel PRIVATE cxx_std_20)
target_link_libraries(trace_kernel PRIVATE ${CTHYB_TARGET})
