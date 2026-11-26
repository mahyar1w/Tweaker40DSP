enable_language(C)

set(TWEAKER40_PLUGIN_FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND TWEAKER40_PLUGIN_FORMATS AU)
endif()

juce_add_plugin(Tweaker40DSP
    VERSION ${PROJECT_VERSION}
    COMPANY_NAME "Tweaker40DSP"
    PLUGIN_MANUFACTURER_CODE Twkr
    PLUGIN_CODE Tw40
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Fx Distortion
    FORMATS ${TWEAKER40_PLUGIN_FORMATS}
    PLUGIN_NAME "Tweaker 40"
    PRODUCT_NAME "Tweaker40DSP")

target_sources(Tweaker40DSP
    PRIVATE
        DspPassthroughStub.h
        PreampControlMapper.h
        PluginProcessor.h
        PluginProcessor.cpp
        ${CMAKE_SOURCE_DIR}/Source/UI/Tweaker40Editor.h)

target_compile_features(Tweaker40DSP PUBLIC cxx_std_20)

target_compile_definitions(Tweaker40DSP
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0)

target_link_libraries(Tweaker40DSP
    PRIVATE
        juce::juce_audio_utils
    PUBLIC
        tweaker40_circuit_contract
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)

# Alias JUCE's shared-code static library so tests link once without double-compiling JUCE modules.
add_library(tweaker40_plugin_core ALIAS Tweaker40DSP)

if(BUILD_TESTING)
    add_executable(tweaker40_plugin_test
        ${CMAKE_SOURCE_DIR}/Tests/Plugin/PluginPassthroughTest.cpp)

    target_include_directories(tweaker40_plugin_test
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            $<TARGET_PROPERTY:Tweaker40DSP,INCLUDE_DIRECTORIES>)

    target_compile_definitions(tweaker40_plugin_test
        PRIVATE
            JucePlugin_Build_Standalone=0)

    target_link_libraries(tweaker40_plugin_test
        PRIVATE
            tweaker40_plugin_core)

    add_test(NAME plugin_passthrough COMMAND tweaker40_plugin_test)
endif()

juce_add_plugin(Tweaker40Math
    VERSION ${PROJECT_VERSION}
    COMPANY_NAME "Tweaker40DSP"
    PLUGIN_MANUFACTURER_CODE Twkr
    PLUGIN_CODE TwMt
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Fx Distortion
    FORMATS ${TWEAKER40_PLUGIN_FORMATS}
    PLUGIN_NAME "Tweaker 40 Math"
    PRODUCT_NAME "Tweaker40Math")

target_sources(Tweaker40Math PRIVATE PluginProcessor.cpp)
target_compile_features(Tweaker40Math PUBLIC cxx_std_20)
target_include_directories(Tweaker40Math PUBLIC "${CMAKE_SOURCE_DIR}/Source")
target_compile_definitions(Tweaker40Math PUBLIC
    TWEAKER40_MATH_PLUGIN=1
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(Tweaker40Math PRIVATE juce::juce_audio_utils
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)

if(BUILD_TESTING)
    add_executable(tweaker40_math_plugin_test "${CMAKE_SOURCE_DIR}/Tests/Plugin/MathPluginTest.cpp")
    target_include_directories(tweaker40_math_plugin_test PRIVATE $<TARGET_PROPERTY:Tweaker40Math,INCLUDE_DIRECTORIES>)
    target_compile_definitions(tweaker40_math_plugin_test PRIVATE JucePlugin_Build_Standalone=0)
    target_compile_options(tweaker40_math_plugin_test PRIVATE -UNDEBUG)
    target_link_libraries(tweaker40_math_plugin_test PRIVATE Tweaker40Math)
    add_test(NAME math_plugin COMMAND tweaker40_math_plugin_test)
endif()
