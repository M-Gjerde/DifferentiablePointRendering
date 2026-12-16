# AdaptiveCpp's launcher replaces clang++ with acpp even in clang-scan-deps.
# Clang interprets the "cpp" suffix as preprocessor mode and warns about -c.
# Set the C++ driver mode only for module scans.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
        AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU"
        AND CMAKE_CXX_SCANDEP_SOURCE)
    string(REPLACE "<CMAKE_CXX_COMPILER>" "<CMAKE_CXX_COMPILER> --driver-mode=g++"
        CMAKE_CXX_SCANDEP_SOURCE "${CMAKE_CXX_SCANDEP_SOURCE}")
endif()

find_program(PALE_BUILD_PYTHON NAMES python3 python REQUIRED)

option(PALE_DEFAULT_SURFEL_BUFFERS_ONLY
    "Size native surfel traversal buffers for the default layer and hit limits" OFF)
if(PALE_DEFAULT_SURFEL_BUFFERS_ONLY)
    add_compile_definitions(PALE_DEFAULT_SURFEL_BUFFERS_ONLY=1)
endif()

# Additional sources are module-free kernels. Keep their device compiler
# options out of clang-scan-deps.
function(pale_add_sycl_to_target target)
    if(ARGN AND ACPP_EXTRA_COMPILE_OPTIONS)
        set_source_files_properties(${ARGN} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    endif()
    add_sycl_to_target(TARGET ${target} SOURCES ${ARGN})

    # AdaptiveCpp substitutes acpp for the compiler after any CMake launchers.
    # Keep existing launchers (e.g. ccache) inside ours so we see the final depfile.
    set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/acpp_launcher.py")
    foreach(stage COMPILER LINKER)
        get_property(launchers TARGET ${target} PROPERTY CXX_${stage}_LAUNCHER)
        set_property(TARGET ${target} PROPERTY CXX_${stage}_LAUNCHER
            "${PALE_BUILD_PYTHON}" "${script}" "${CMAKE_CURRENT_BINARY_DIR}/device-temporaries" ${launchers})
    endforeach()
endfunction()
