# CompilerPolicy.cmake — Enforces C++23, std::expected, and deterministic FP semantics
# Modeled after YUKIKEDA/cxxgpr-lite.

include_guard(GLOBAL)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

function(barygrad_configure_compiler_policy)
  set(CMAKE_CXX_STANDARD 23 PARENT_SCOPE)
  set(CMAKE_CXX_STANDARD_REQUIRED ON PARENT_SCOPE)
  set(CMAKE_CXX_EXTENSIONS OFF PARENT_SCOPE)

  if(MSVC)
    if(MSVC_VERSION LESS 1940)
      message(FATAL_ERROR
        "Barygrad requires Visual Studio 2022 17.10+ (MSVC_VERSION >= 1940) for C++23 std::expected support. "
        "Detected MSVC_VERSION=${MSVC_VERSION}.")
    endif()
    check_cxx_compiler_flag("/std:c++23" BARYGRAD_HAS_MSVC_CXX23)
    if(BARYGRAD_HAS_MSVC_CXX23)
      set(_barygrad_std_flag "/std:c++23")
    else()
      set(_barygrad_std_flag "/std:c++23preview")
    endif()
    set(BARYGRAD_CXX_STD_FLAG "${_barygrad_std_flag}" CACHE INTERNAL "MSVC C++23 flag")
    set(BARYGRAD_FP_FLAGS "/fp:precise" CACHE INTERNAL "Deterministic FP flags")
  else()
    set(BARYGRAD_CXX_STD_FLAG "-std=c++23" CACHE INTERNAL "POSIX C++23 flag")
    set(BARYGRAD_FP_FLAGS "-fno-fast-math" CACHE INTERNAL "Deterministic FP flags")
  endif()

  # Verify standard library std::expected availability (GCC 12.2+ / Clang 16+ / MSVC 19.40+)
  set(CMAKE_REQUIRED_FLAGS "${BARYGRAD_CXX_STD_FLAG}")
  check_cxx_source_compiles("
    #include <expected>
    #if !defined(__cpp_lib_expected) || (__cpp_lib_expected < 202202L)
    #error std::expected is required
    #endif
    int main() {
      std::expected<int, int> ok{42};
      std::expected<int, int> err{std::unexpected(-1)};
      return (ok.has_value() && *ok == 42 && !err.has_value() && err.error() == -1) ? 0 : 1;
    }
  " BARYGRAD_HAS_STD_EXPECTED)
  unset(CMAKE_REQUIRED_FLAGS)

  if(NOT BARYGRAD_HAS_STD_EXPECTED)
    message(FATAL_ERROR
      "Barygrad requires a C++23 standard library with std::expected (__cpp_lib_expected >= 202202L).")
  endif()
endfunction()

function(barygrad_apply_target_options TARGET_NAME)
  target_compile_features(${TARGET_NAME} PUBLIC cxx_std_23)
  if(MSVC)
    target_compile_options(${TARGET_NAME} PRIVATE
      ${BARYGRAD_CXX_STD_FLAG}
      ${BARYGRAD_FP_FLAGS}
      /W4
      /utf-8
      /EHsc
    )
  else()
    target_compile_options(${TARGET_NAME} PRIVATE
      ${BARYGRAD_FP_FLAGS}
      -Wall
      -Wextra
      -Wpedantic
    )
  endif()
endfunction()
