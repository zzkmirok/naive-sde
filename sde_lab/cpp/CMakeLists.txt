cmake_minimum_required(VERSION 3.16)
project(sde_lab_cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Fetch GoogleTest
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
FetchContent_MakeAvailable(googletest)

# Header-only library
add_library(sde_lab INTERFACE)
target_include_directories(sde_lab INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Tests
enable_testing()

add_executable(test_brownian tests/test_brownian.cpp)
target_link_libraries(test_brownian PRIVATE sde_lab GTest::gtest_main)
add_test(NAME test_brownian COMMAND test_brownian)

add_executable(test_solvers tests/test_solvers.cpp)
target_link_libraries(test_solvers PRIVATE sde_lab GTest::gtest_main)
add_test(NAME test_solvers COMMAND test_solvers)

add_executable(test_models tests/test_models.cpp)
target_link_libraries(test_models PRIVATE sde_lab GTest::gtest_main)
add_test(NAME test_models COMMAND test_models)

# Examples
add_executable(example_brownian examples/brownian_example.cpp)
target_link_libraries(example_brownian PRIVATE sde_lab)

add_executable(example_gbm examples/gbm_example.cpp)
target_link_libraries(example_gbm PRIVATE sde_lab)

add_executable(example_ou examples/ou_example.cpp)
target_link_libraries(example_ou PRIVATE sde_lab)
