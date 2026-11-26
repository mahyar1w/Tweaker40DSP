#pragma once

#include "DSP/RealtimeSafetyMonitor.h"
#include "PreampControlMapper.h"
#ifdef TWEAKER40_MATH_PLUGIN
#include "Math/MathAmp.h"
#endif

#include <atomic>
#include <cmath>
#include <juce_audio_processors/juce_audio_processors.h>

namespace tweaker40::plugin {

namespace ParamIDs {
inline constexpr const char* gain = "gain";
inline constexpr const char* master = "master";
inline constexpr const char* bass = "bass";
inline constexpr const char* mid = "mid";
inline constexpr const char* treble = "treble";
inline constexpr const char* tight = "tight";
inline constexpr const char* bright = "bright";
inline constexpr const char* deep = "deep";
inline constexpr const char* vintageModern = "vintage_modern";
inline constexpr const char* voicing = "voicing";
inline constexpr const char* cleanHot = "clean_hot";
inline constexpr const char* midCut = "mid_cut";
} // namespace ParamIDs

class Tweaker40AudioProcessor final : public juce::AudioProcessor {
public:
    Tweaker40AudioProcessor();
    ~Tweaker40AudioProcessor() override = default;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) override;
    using juce::AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    const juce::String getName() const override;

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram(int index) override;
    const juce::String getProgramName(int index) override;
    void changeProgramName(int index, const juce::String& newName) override;

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

#ifndef TWEAKER40_MATH_PLUGIN
    void setCircuitEngineEnabled(bool enabled) noexcept
    {
        circuitEngineEnabled_.store(enabled, std::memory_order_relaxed);
    }
    [[nodiscard]] bool circuitEngineEnabled() const noexcept
    {
        return circuitEngineEnabled_.load(std::memory_order_relaxed);
    }

    void setEngineCalibration(double inputScaleVolts, double outputScale) noexcept
    {
        const double safeIn =
            (std::isfinite(inputScaleVolts) && inputScaleVolts > 0.0) ? inputScaleVolts : 1.0;
        const double safeOut =
            (std::isfinite(outputScale) && outputScale > 0.0) ? outputScale : 1.0;
        inputScaleVolts_.store(safeIn, std::memory_order_relaxed);
        outputScale_.store(safeOut, std::memory_order_relaxed);
        useReferenceCalibration_.store(false, std::memory_order_relaxed);
    }

    void enableCalibratedCircuitEngine(bool useReferenceCalibration = false) noexcept
    {
        const auto calibrated = tweaker40::amp::Tweaker40AmpControls::withNominalPluginCalibration();
        setEngineCalibration(calibrated.inputScaleVolts, calibrated.outputScale);
        useReferenceCalibration_.store(useReferenceCalibration, std::memory_order_relaxed);
        setCircuitEngineEnabled(true);
    }
#endif

    [[nodiscard]] const tweaker40::dsp::RealtimeSafetyMonitor& safetyMonitor() const noexcept
    {
        return safetyMonitor_;
    }

    struct EditorTelemetry {
        double bPlusOtCtVolts;
        double cpuLoadPercent;
        std::size_t overruns;
    };

    [[nodiscard]] EditorTelemetry editorTelemetry() const noexcept;

    [[nodiscard]] juce::AudioProcessorValueTreeState& apvts() noexcept { return apvts_; }
    [[nodiscard]] const juce::AudioProcessorValueTreeState& apvts() const noexcept { return apvts_; }
    [[nodiscard]] const PreampControlMapper& controlMapper() const noexcept { return controlMapper_; }
#ifndef TWEAKER40_MATH_PLUGIN
    [[nodiscard]] const tweaker40::amp::Tweaker40Amp& ampEngine() const noexcept { return ampEngine_; }
#endif

private:
    struct ParamPointers {
        const std::atomic<float>* gain = nullptr;
        const std::atomic<float>* master = nullptr;
        const std::atomic<float>* bass = nullptr;
        const std::atomic<float>* mid = nullptr;
        const std::atomic<float>* treble = nullptr;
        const std::atomic<float>* tight = nullptr;
        const std::atomic<float>* bright = nullptr;
        const std::atomic<float>* deep = nullptr;
        const std::atomic<float>* vintageModern = nullptr;
        const std::atomic<float>* voicing = nullptr;
        const std::atomic<float>* cleanHot = nullptr;
        const std::atomic<float>* midCut = nullptr;
    };

    [[nodiscard]] RawParameterSnapshot readParameterSnapshot() const noexcept;

    void publishEditorTelemetry() noexcept;

#ifndef TWEAKER40_MATH_PLUGIN
    [[nodiscard]] tweaker40::amp::Tweaker40AmpControls circuitControls(
        const PreampMappedControls& mapped) const noexcept;
#endif

    PreampControlMapper controlMapper_;
#ifdef TWEAKER40_MATH_PLUGIN
    tweaker40::math::MathAmp ampEngine_;
#else
    tweaker40::amp::Tweaker40Amp ampEngine_;
#endif
    tweaker40::dsp::RealtimeSafetyMonitor safetyMonitor_;
    static_assert(std::atomic<bool>::is_always_lock_free);
    static_assert(std::atomic<double>::is_always_lock_free);
    static_assert(std::atomic<std::size_t>::is_always_lock_free);
    std::atomic<double> editorBPlusOtCtVolts_{0.0};
    std::atomic<double> editorCpuLoadPercent_{0.0};
    std::atomic<std::size_t> editorOverruns_{0};
#ifndef TWEAKER40_MATH_PLUGIN
    std::atomic<bool> circuitEngineEnabled_{false};
    std::atomic<double> inputScaleVolts_{1.0};
    std::atomic<double> outputScale_{1.0};
    std::atomic<bool> useReferenceCalibration_{false};
#endif
    int currentProgram_{0};
    juce::AudioProcessorValueTreeState apvts_;
    ParamPointers paramPointers_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(Tweaker40AudioProcessor)
};

} // namespace tweaker40::plugin
