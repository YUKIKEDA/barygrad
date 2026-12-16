find_package(GTest REQUIRED)

set(_test_sources
  test_rasterize_cpu.cpp
  test_gradient_check.cpp
  test_reference_compare.cpp
  test_texture_and_clip.cpp
  test_wave1_device_safety_buffers.cpp
  test_wave2_conventions_multicam_edgegrad.cpp
  test_wave3_losses_regularizers_uadam.cpp
  test_wave4_elastic_filter.cpp
  test_wave5_elastic_filter_accel.cpp
  test_wave6_progress_and_gpu_pipeline.cpp
)

if(BARYGRAD_ENABLE_D3D12)
  list(APPEND _test_sources test_d3d12_parity.cpp)
endif()

add_executable(barygrad_tests ${_test_sources})
target_link_libraries(barygrad_tests PRIVATE
  barygrad::barygrad
  GTest::gtest_main
)
target_compile_definitions(barygrad_tests PRIVATE
  BARYGRAD_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
if(MSVC)
  target_compile_options(barygrad_tests PRIVATE /W4 /utf-8 /EHsc)
else()
  target_compile_options(barygrad_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(GoogleTest)
gtest_discover_tests(barygrad_tests)
