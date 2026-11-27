cmake_minimum_required(VERSION 3.16)
project(gstcu264 VERSION 0.2.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0 gstreamer-video-1.0)

if(NOT DEFINED CU264_TARGET)
    find_library(CU264_LIB NAMES cu264 HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_CURRENT_SOURCE_DIR}/../../build REQUIRED)
    set(CU264_TARGET "${CU264_LIB}")
endif()

add_library(gstcu264 MODULE gstcu264.c)
target_include_directories(gstcu264 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(gstcu264 PRIVATE PkgConfig::GST ${CU264_TARGET})

if(WIN32)
    set_target_properties(gstcu264 PROPERTIES PREFIX "")
endif()

install(TARGETS gstcu264 LIBRARY DESTINATION lib/gstreamer-1.0 RUNTIME DESTINATION lib/gstreamer-1.0)
