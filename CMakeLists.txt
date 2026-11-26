cmake_minimum_required(VERSION 3.22)
project(Tweaker40DSP VERSION 0.1.0 LANGUAGES C CXX)

add_library(tweaker40_circuit_contract INTERFACE)
target_compile_features(tweaker40_circuit_contract INTERFACE cxx_std_20)
target_include_directories(tweaker40_circuit_contract INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/Source)

include(CTest)
if(BUILD_TESTING)
    add_executable(tweaker40_contract_test Tests/Contract.cpp)
    target_link_libraries(tweaker40_contract_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME circuit_contract COMMAND tweaker40_contract_test)

    add_executable(tweaker40_linear_mna_test Tests/Core/LinearMnaTest.cpp)
    target_link_libraries(tweaker40_linear_mna_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME linear_mna COMMAND tweaker40_linear_mna_test)

    add_executable(tweaker40_triode12ax7_test Tests/Devices/Triode12AX7Test.cpp)
    target_link_libraries(tweaker40_triode12ax7_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME triode_12ax7 COMMAND tweaker40_triode12ax7_test)

    add_executable(tweaker40_v1a_stage_test Tests/Amp/V1AStageTest.cpp)
    target_link_libraries(tweaker40_v1a_stage_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME v1a_stage COMMAND tweaker40_v1a_stage_test)

    add_executable(tweaker40_opamp_ne5532_test Tests/Devices/OpAmpNE5532Test.cpp)
    target_link_libraries(tweaker40_opamp_ne5532_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME opamp_ne5532 COMMAND tweaker40_opamp_ne5532_test)

    add_executable(tweaker40_preamp_stage_test Tests/Amp/PreampStageTest.cpp)
    target_link_libraries(tweaker40_preamp_stage_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME preamp_stage COMMAND tweaker40_preamp_stage_test)

    add_executable(tweaker40_pentode6l6_test Tests/Devices/Pentode6L6Test.cpp)
    target_link_libraries(tweaker40_pentode6l6_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME pentode_6l6 COMMAND tweaker40_pentode6l6_test)

    add_executable(tweaker40_power_amp_stage_test Tests/Amp/PowerAmpStageTest.cpp)
    target_link_libraries(tweaker40_power_amp_stage_test PRIVATE tweaker40_circuit_contract)
    add_test(
        NAME power_amp_stage
        COMMAND tweaker40_power_amp_stage_test
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(tweaker40_fx_loop_stage_test Tests/Amp/FxLoopStageTest.cpp)
    target_link_libraries(tweaker40_fx_loop_stage_test PRIVATE tweaker40_circuit_contract)
    add_test(
        NAME fx_loop_stage
        COMMAND tweaker40_fx_loop_stage_test
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(tweaker40_full_amp_test Tests/Amp/Tweaker40AmpTest.cpp)
    target_link_libraries(tweaker40_full_amp_test PRIVATE tweaker40_circuit_contract)
    add_test(NAME tweaker40_amp COMMAND tweaker40_full_amp_test)

    add_executable(tweaker40_realtime_benchmark Benchmarks/AmpRealtimeBenchmark.cpp)
    target_link_libraries(tweaker40_realtime_benchmark PRIVATE tweaker40_circuit_contract)
    target_compile_options(tweaker40_realtime_benchmark PRIVATE -O3 -Wall -Wextra -Wpedantic -Wfloat-equal)
    add_test(NAME realtime_benchmark COMMAND tweaker40_realtime_benchmark)

    add_executable(tweaker40_math_benchmark Benchmarks/MathAmpBenchmark.cpp)
    target_link_libraries(tweaker40_math_benchmark PRIVATE tweaker40_circuit_contract)

    foreach(_test_target IN ITEMS
        tweaker40_contract_test
        tweaker40_linear_mna_test
        tweaker40_triode12ax7_test
        tweaker40_v1a_stage_test
        tweaker40_opamp_ne5532_test
        tweaker40_preamp_stage_test
        tweaker40_pentode6l6_test
        tweaker40_power_amp_stage_test
        tweaker40_fx_loop_stage_test
        tweaker40_full_amp_test
        tweaker40_realtime_benchmark)
        target_compile_options(${_test_target} PRIVATE -UNDEBUG)
    endforeach()
endif()

option(TWEAKER40_BUILD_PLUGIN "Build the JUCE 8 VST3, AU (macOS), and standalone plugins" OFF)
set(TWEAKER40_JUCE_SOURCE_DIR "" CACHE PATH "Optional path to a local JUCE 8 source tree")
set(TWEAKER40_JUCE_GIT_TAG "8.0.4" CACHE STRING "JUCE 8 Git tag fetched when no local JUCE install is provided")

if(TWEAKER40_BUILD_PLUGIN)
    find_package(JUCE 8 CONFIG QUIET)
    if(NOT JUCE_FOUND)
        if(TWEAKER40_JUCE_SOURCE_DIR AND EXISTS "${TWEAKER40_JUCE_SOURCE_DIR}/CMakeLists.txt")
            add_subdirectory("${TWEAKER40_JUCE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/JUCE" EXCLUDE_FROM_ALL)
        else()
            include(FetchContent)
            set(JUCE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
            set(JUCE_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
            FetchContent_Declare(
                JUCE
                GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
                GIT_TAG "${TWEAKER40_JUCE_GIT_TAG}"
                GIT_SHALLOW TRUE
                SYSTEM
                EXCLUDE_FROM_ALL)
            FetchContent_MakeAvailable(JUCE)
        endif()
    endif()
    add_subdirectory(Source/Plugin)
endif()
