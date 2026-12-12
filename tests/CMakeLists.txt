find_package(GTest REQUIRED)

add_executable(barygrad_tests
  test_rasterize_cpu.cpp
  test_gradient_check.cpp
  test_nvdiffrast_compare.cpp
)
target_link_libraries(barygrad_tests PRIVATE
  barygrad::cpu
  GTest::gtest_main
)
target_compile_definitions(barygrad_tests PRIVATE
  BARYGRAD_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
if(NOT MSVC)
  target_compile_options(barygrad_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(GoogleTest)
gtest_discover_tests(barygrad_tests)
