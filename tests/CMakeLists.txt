find_package(GTest REQUIRED)

set(_test_sources
  test_rasterize_cpu.cpp
  test_gradient_check.cpp
  test_reference_compare.cpp
  test_texture_and_clip.cpp
  test_device_safety_and_buffers.cpp
  test_conventions_multicam_and_silhouette.cpp
  test_losses_regularizers_and_uniform_adam.cpp
  test_elastic_filter.cpp
  test_elastic_filter_accelerated.cpp
  test_elastic_component_isolation.cpp
  test_progress_and_gpu_pipeline.cpp
  test_depth_peeling.cpp
)

if(BARYGRAD_ENABLE_D3D12)
  list(APPEND _test_sources
    test_d3d12_parity.cpp
    test_optimizer_multilayer.cpp
  )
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
