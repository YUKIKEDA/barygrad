cmake_minimum_required(VERSION 3.21)
project(barygrad VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(BARYGRAD_ENABLE_D3D12 "Build Direct3D 12 GPU backend (Windows only)" ${WIN32})
option(BARYGRAD_BUILD_TESTS "Build GoogleTest suite" ${PROJECT_IS_TOP_LEVEL})
option(BARYGRAD_BUILD_EXAMPLES "Build example executables" ${PROJECT_IS_TOP_LEVEL})

# ── 1. barygrad::cpu (Zero external dependencies, C++23, cross-platform) ────
add_library(barygrad_cpu STATIC
  src/cpu/rasterizer.cpp
  src/cpu/interpolate.cpp
  src/cpu/antialias.cpp
)
add_library(barygrad::cpu ALIAS barygrad_cpu)

target_compile_features(barygrad_cpu PUBLIC cxx_std_23)
target_include_directories(barygrad_cpu
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
  target_compile_options(barygrad_cpu PRIVATE /W4 /utf-8 /EHsc)
else()
  target_compile_options(barygrad_cpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ── 2. barygrad::d3d12 (Windows Direct3D 12 backend with embedded DXIL) ─────
set(_install_targets barygrad_cpu barygrad)

if(BARYGRAD_ENABLE_D3D12)
  if(NOT WIN32)
    message(FATAL_ERROR "BARYGRAD_ENABLE_D3D12 requires Windows.")
  endif()

  include(cmake/CompileShaders.cmake)

  add_library(barygrad_d3d12 STATIC
    src/d3d12/context_stub.cpp
  )
  add_library(barygrad::d3d12 ALIAS barygrad_d3d12)

  set(_shader_hdr_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/shaders")
  barygrad_compile_shaders(barygrad_d3d12 "${_shader_hdr_dir}")

  target_compile_definitions(barygrad_d3d12 PUBLIC BARYGRAD_HAS_D3D12=1)
  target_include_directories(barygrad_d3d12
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${_shader_hdr_dir}
  )
  target_link_libraries(barygrad_d3d12
    PUBLIC barygrad::cpu
    PRIVATE d3d12 dxgi
  )
  if(MSVC)
    target_compile_options(barygrad_d3d12 PRIVATE /W4 /utf-8 /EHsc)
  endif()

  list(APPEND _install_targets barygrad_d3d12)
endif()

# ── 3. barygrad::barygrad (Umbrella interface target) ───────────────────────
add_library(barygrad INTERFACE)
add_library(barygrad::barygrad ALIAS barygrad)
target_link_libraries(barygrad INTERFACE
  barygrad_cpu
  $<$<BOOL:${BARYGRAD_ENABLE_D3D12}>:barygrad_d3d12>
)

# ── 4. Install & Export (vcpkg / find_package ready) ────────────────────────
install(TARGETS ${_install_targets}
  EXPORT barygradTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/barygrad
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

configure_package_config_file(
  cmake/barygradConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/barygradConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_DATADIR}/barygrad"
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/barygradConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(EXPORT barygradTargets
  FILE barygradTargets.cmake
  NAMESPACE barygrad::
  DESTINATION "${CMAKE_INSTALL_DATADIR}/barygrad"
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/barygradConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/barygradConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/barygrad"
)

# ── 5. Examples & Tests ─────────────────────────────────────────────────────
if(BARYGRAD_BUILD_EXAMPLES)
  add_executable(barygrad_mesh_opt_cpu examples/mesh_opt_cpu.cpp)
  target_link_libraries(barygrad_mesh_opt_cpu PRIVATE barygrad::cpu)
  if(NOT MSVC)
    target_compile_options(barygrad_mesh_opt_cpu PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

if(BARYGRAD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
