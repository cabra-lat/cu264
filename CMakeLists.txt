cmake_minimum_required(VERSION 3.16)
project(cu264 VERSION 0.3.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

include(GNUInstallDirs)

set(CU264_SRCS
    src/cu264_common.c
    src/cu264_enc.c
    src/cu264_dec.c
)

add_library(cu264_shared SHARED ${CU264_SRCS})
target_include_directories(cu264_shared PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_definitions(cu264_shared PRIVATE CU264_BUILD_SHARED)
set_target_properties(cu264_shared PROPERTIES
    OUTPUT_NAME cu264
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    PREFIX "${CMAKE_SHARED_LIBRARY_PREFIX}"
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
)
if(WIN32 AND NOT MSVC)
    set_target_properties(cu264_shared PROPERTIES PREFIX "")
endif()

add_library(cu264_static STATIC ${CU264_SRCS})
target_include_directories(cu264_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(MSVC)
    set_target_properties(cu264_static PROPERTIES OUTPUT_NAME cu264_static)
else()
    set_target_properties(cu264_static PROPERTIES OUTPUT_NAME cu264 POSITION_INDEPENDENT_CODE ON)
endif()

find_library(MATH_LIB m)
if(UNIX)
    foreach(tgt cu264_shared cu264_static)
        target_link_libraries(${tgt} PRIVATE ${CMAKE_DL_LIBS})
        if(MATH_LIB)
            target_link_libraries(${tgt} PRIVATE ${MATH_LIB})
        endif()
    endforeach()
endif()

foreach(tgt cu264_shared cu264_static)
    if(MSVC)
        target_compile_options(${tgt} PRIVATE /W4 /O2)
        target_compile_definitions(${tgt} PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -O3)
    endif()
endforeach()

add_executable(cu264_cli tools/cu264_cli.c)
set_target_properties(cu264_cli PROPERTIES OUTPUT_NAME cu264)
target_link_libraries(cu264_cli PRIVATE cu264_static)
target_compile_definitions(cu264_cli PRIVATE CU264_VERSION="${PROJECT_VERSION}")
if(MSVC)
    target_compile_options(cu264_cli PRIVATE /W4 /O2)
    target_compile_definitions(cu264_cli PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(cu264_cli PRIVATE -Wall -Wextra -O3)
endif()

install(TARGETS cu264_cli cu264_shared cu264_static
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/cu264.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

enable_testing()
add_test(NAME cu264_cli_help COMMAND cu264_cli --help)
add_test(NAME cu264_cli_version COMMAND cu264_cli --version)
