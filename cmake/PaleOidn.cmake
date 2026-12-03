# Use the same SDK for the standalone Python module and the viewer.
find_package(OpenImageDenoise 2.3 CONFIG QUIET)
if(NOT OpenImageDenoise_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    include(FetchContent)
    FetchContent_Declare(oidn_sdk
        URL https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz
        URL_HASH SHA256=743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6)
    FetchContent_MakeAvailable(oidn_sdk)
    find_package(OpenImageDenoise 2.3 CONFIG REQUIRED PATHS "${oidn_sdk_SOURCE_DIR}" NO_DEFAULT_PATH)
elseif(NOT OpenImageDenoise_FOUND)
    message(FATAL_ERROR "Set OpenImageDenoise_DIR to an OIDN 2.3+ SDK, or disable OIDN "
        "with PALE_TRAINING_OIDN=OFF and REALTIME_VIEWER_OIDN=OFF.")
endif()
