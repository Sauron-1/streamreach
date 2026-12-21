cmake_minimum_required(VERSION 3.24)
project(streamreach VERSION 0.3.0 LANGUAGES CXX)

option(STREAMREACH_CUDA "Build the NVIDIA CUDA backend in addition to OpenMP" OFF)
option(STREAMREACH_NATIVE "Optimize CPU code for this build machine" OFF)
option(STREAMREACH_SIMD "Use xsimd in the CPU integration kernel" ON)
option(STREAMREACH_REFERENCE "Build the independent benchmark reference" OFF)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
include(FetchContent)

# A checkout in this project takes precedence over installed packages.
set(PYBIND11_FINDPYTHON ON)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/pybind11/CMakeLists.txt")
    message(STATUS "Using thirdparty/pybind11")
    add_subdirectory(thirdparty/pybind11 EXCLUDE_FROM_ALL)
else()
    # Also search the config shipped by the active interpreter's pybind11 wheel.
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE _pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    find_package(pybind11 2.12 CONFIG QUIET HINTS "${_pybind11_dir}")
    if(pybind11_FOUND)
        message(STATUS "Using installed pybind11 ${pybind11_VERSION} in ${pybind11_DIR}")
    else()
        message(STATUS "Using FetchContent for pybind11 (GitHub, v3.0.1)")
        FetchContent_Declare(pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v3.0.1
            GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(pybind11)
    endif()
endif()
if(NOT COMMAND pybind11_add_module)
    message(FATAL_ERROR "pybind11 is unavailable. Place its source in thirdparty/pybind11, "
        "install pybind11 2.12 or newer, or allow CMake to fetch it.")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

# CMake initializes the target architecture when add_library runs, even
# when its CUDA translation unit is added later with target_sources.
if(STREAMREACH_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

add_library(streamreach_core STATIC src/cpu.cpp src/results.cpp)
target_include_directories(streamreach_core PUBLIC include)
target_compile_features(streamreach_core PUBLIC cxx_std_17)
target_link_libraries(streamreach_core PUBLIC OpenMP::OpenMP_CXX)
set_target_properties(streamreach_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(STREAMREACH_SIMD)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/xsimd/CMakeLists.txt")
        message(STATUS "Using thirdparty/xsimd")
        add_subdirectory(thirdparty/xsimd EXCLUDE_FROM_ALL)
        if(NOT TARGET xsimd)
            message(FATAL_ERROR "thirdparty/xsimd must define the xsimd target.")
        endif()
        target_link_libraries(streamreach_core PRIVATE xsimd)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/xsimd/include/xsimd/xsimd.hpp")
        message(STATUS "Using headers in thirdparty/xsimd")
        target_include_directories(streamreach_core SYSTEM PRIVATE thirdparty/xsimd/include)
    else()
        # xsimd's version file only matches a single major version.
        find_package(xsimd CONFIG QUIET)
        if(TARGET xsimd AND xsimd_VERSION VERSION_GREATER_EQUAL 13)
            message(STATUS "Using installed xsimd ${xsimd_VERSION} in ${xsimd_DIR}")
            target_link_libraries(streamreach_core PRIVATE xsimd)
        else()
            # Use the headers without adding xsimd's install rules to the wheel.
            message(STATUS "Using FetchContent for xsimd (GitHub, 14.0.0)")
            FetchContent_Declare(xsimd
                GIT_REPOSITORY https://github.com/xtensor-stack/xsimd.git
                GIT_TAG 14.0.0
                GIT_SHALLOW TRUE
                SOURCE_SUBDIR include)
            FetchContent_MakeAvailable(xsimd)
            if(NOT EXISTS "${xsimd_SOURCE_DIR}/include/xsimd/xsimd.hpp")
                message(FATAL_ERROR "xsimd is unavailable. Supply thirdparty/xsimd, install xsimd 13 "
                    "or newer, allow CMake to fetch it, or set STREAMREACH_SIMD=OFF.")
            endif()
            target_include_directories(streamreach_core SYSTEM PRIVATE "${xsimd_SOURCE_DIR}/include")
        endif()
    endif()
    target_compile_definitions(streamreach_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:STREAMREACH_XSIMD>)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    target_compile_options(streamreach_core PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fno-math-errno;-ffp-contract=fast>")
    if(STREAMREACH_NATIVE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
            target_compile_options(streamreach_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mcpu=native>)
        else()
            target_compile_options(streamreach_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
        endif()
    endif()
endif()

if(STREAMREACH_CUDA)
    target_sources(streamreach_core PRIVATE src/cuda.cu)
    target_compile_definitions(streamreach_core PUBLIC STREAMREACH_WITH_CUDA)
    target_link_libraries(streamreach_core PUBLIC CUDA::cudart_static)
    set_target_properties(streamreach_core PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()

pybind11_add_module(_native MODULE NO_EXTRAS src/bindings.cpp)
target_link_libraries(_native PRIVATE streamreach_core)
# Keep the extension beside __init__.py with single- and multi-config generators.
set_target_properties(_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/streamreach>"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/streamreach>")
configure_file(python/streamreach/__init__.py streamreach/__init__.py COPYONLY)
install(TARGETS _native LIBRARY DESTINATION streamreach RUNTIME DESTINATION streamreach)
install(FILES python/streamreach/__init__.py DESTINATION streamreach)

if(STREAMREACH_REFERENCE)
    pybind11_add_module(_reference MODULE NO_EXTRAS benchmarks/reference.cpp)
    target_compile_features(_reference PRIVATE cxx_std_17)
    target_link_libraries(_reference PRIVATE OpenMP::OpenMP_CXX)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
        target_compile_options(_reference PRIVATE -fno-math-errno)
    endif()
endif()

if(NOT SKBUILD)
    install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION "share/licenses/${PROJECT_NAME}")
    include(CTest)
    if(BUILD_TESTING)
        add_executable(streamreach-indexing tests/indexing.cpp)
        target_include_directories(streamreach-indexing PRIVATE include src)
        target_compile_features(streamreach-indexing PRIVATE cxx_std_17)
        target_link_libraries(streamreach-indexing PRIVATE OpenMP::OpenMP_CXX)
        add_test(NAME streamreach-indexing COMMAND streamreach-indexing)
        set_tests_properties(streamreach-indexing PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME streamreach-pytest
            COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        set_tests_properties(streamreach-pytest PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR};PYTHONDONTWRITEBYTECODE=1;OMP_NUM_THREADS=4")
    endif()
endif()
