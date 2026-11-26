#include "PluginProcessor.h"
#include "DspPassthroughStub.h"
#include "UI/Tweaker40Editor.h"
#ifndef TWEAKER40_MATH_PLUGIN
#include "Amp/ReferenceCalibration.h"
#endif

#include <array>
#include <cmath>
#include <memory>

namespace tweaker40::plugin {

namespace {

struct FactoryPreset {
    const char* name;
    float gain;
    float master;
    float bass;
    float mid;
    float treble;
    bool tight;
    bool bright;
    bool deep;
    bool modern;
    int voicing; // 0 = USA, 1 = AC, 2 = BRIT
    bool hot;
};

#ifdef TWEAKER40_MATH_PLUGIN
constexpr auto stateId = "Tweaker40MathState";

// Knob-and-switch presets mapped to the six AIDA-X captures on the unified Math engine.
constexpr std::array<FactoryPreset, 7> kFactoryPresets{{
    {"Default (Noon)",            0.500f, 0.500f, 0.500f, 0.500f, 0.500f, false, false, false, false, 0, false},
    {"California Clean (AIDA-X)", 0.236f, 0.687f, 0.818f, 0.245f, 0.301f, false, false, false, true,  0, false},
    {"California Crunch (AIDA-X)",0.443f, 0.776f, 0.588f, 0.050f, 0.314f, false, false, false, true,  0, false},
    {"Blues Deluxe (AIDA-X)",     0.357f, 0.815f, 0.857f, 0.076f, 0.254f, true,  false, false, false, 1, false},
    {"Blues Solo (AIDA-X)",       0.239f, 0.977f, 0.626f, 0.767f, 0.078f, true,  false, false, true,  1, false},
    {"British Rhythm (AIDA-X)",   0.323f, 0.658f, 0.946f, 0.020f, 0.567f, false, true,  false, false, 2, false},
    {"British Lead (AIDA-X)",     0.980f, 0.514f, 0.967f, 0.049f, 0.049f, true,  true,  false, true,  2, true},
}};

tweaker40::math::Controls mathControls(const PreampMappedControls& c) noexcept
{
    return {c.gain, c.master, c.bass, c.mid, c.treble, static_cast<int>(c.voicing),
            c.hot, c.effectiveTight, c.bright, c.deep, c.modern, c.midCutEq};
}
#else
constexpr auto stateId = "Tweaker40State";
constexpr double kFactoryCircuitInputScaleVolts = 0.30;
constexpr double kFactoryCircuitOutputScale = 0.070;

// Knob-and-switch presets cross-referenced against Tweaker40Amp at single global calibration (0.30 V / 0.070).
constexpr std::array<FactoryPreset, 7> kFactoryPresets{{
    {"Default (Noon)",            0.500f, 0.500f, 0.500f, 0.500f, 0.500f, false, false, false, false, 0, false},
    {"California Clean (AIDA-X)", 0.191f, 0.500f, 0.482f, 0.581f, 0.796f, true,  true,  false, true,  0, true},
    {"California Crunch (AIDA-X)",0.287f, 0.481f, 0.257f, 0.468f, 0.980f, false, true,  false, true,  0, true},
    {"Blues Deluxe (AIDA-X)",     0.252f, 0.506f, 0.451f, 0.556f, 0.700f, true,  false, false, false, 1, true},
    {"Blues Solo (AIDA-X)",       0.257f, 0.572f, 0.226f, 0.884f, 0.774f, true,  false, false, false, 1, true},
    {"British Rhythm (AIDA-X)",   0.260f, 0.508f, 0.160f, 0.658f, 0.929f, true,  true,  false, true,  2, true},
    {"British Lead (AIDA-X)",     0.351f, 0.980f, 0.524f, 0.562f, 0.980f, true,  true,  false, true,  2, true},
}};
#endif

} // namespace

Tweaker40AudioProcessor::Tweaker40AudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true))
    , apvts_(*this, nullptr, juce::Identifier{stateId}, createParameterLayout())
    , paramPointers_{
          apvts_.getRawParameterValue(ParamIDs::gain),
          apvts_.getRawParameterValue(ParamIDs::master),
          apvts_.getRawParameterValue(ParamIDs::bass),
          apvts_.getRawParameterValue(ParamIDs::mid),
          apvts_.getRawParameterValue(ParamIDs::treble),
          apvts_.getRawParameterValue(ParamIDs::tight),
          apvts_.getRawParameterValue(ParamIDs::bright),
          apvts_.getRawParameterValue(ParamIDs::deep),
          apvts_.getRawParameterValue(ParamIDs::vintageModern),
          apvts_.getRawParameterValue(ParamIDs::voicing),
          apvts_.getRawParameterValue(ParamIDs::cleanHot),
          apvts_.getRawParameterValue(ParamIDs::midCut),
      }
{
}

juce::AudioProcessorValueTreeState::ParameterLayout Tweaker40AudioProcessor::createParameterLayout()
{
    struct FloatParamSpec {
        const char* id;
        const char* name;
        float defaultValue;
    };

    struct BoolParamSpec {
        const char* id;
        const char* name;
        bool defaultValue;
    };

    constexpr std::array<FloatParamSpec, 5> kFloatParams{{
        {ParamIDs::gain, "Gain", 0.5f},
        {ParamIDs::master, "Master", 0.5f},
        {ParamIDs::bass, "Bass", 0.5f},
        {ParamIDs::mid, "Mid", 0.5f},
        {ParamIDs::treble, "Treble", 0.5f},
    }};

    constexpr std::array<BoolParamSpec, 3> kBoolParams{{
        {ParamIDs::tight, "Tight", false},
        {ParamIDs::bright, "Bright", false},
        {ParamIDs::deep, "Deep", false},
    }};

    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    for (const auto& spec : kFloatParams)
    {
        layout.add(std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{spec.id, 1},
            spec.name,
            juce::NormalisableRange<float>{0.0f, 1.0f},
            spec.defaultValue));
    }

    for (const auto& spec : kBoolParams)
    {
        layout.add(std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{spec.id, 1},
            spec.name,
            spec.defaultValue));
    }

    layout.add(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{ParamIDs::vintageModern, 1},
        "Vintage/Modern",
        juce::StringArray{"Vintage", "Modern"},
        0));

    layout.add(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{ParamIDs::voicing, 1},
        "Voicing",
        juce::StringArray{"USA", "AC", "BRIT"},
        0));

    layout.add(std::make_unique<juce::AudioParameterChoice>(
        juce::ParameterID{ParamIDs::cleanHot, 1},
        "Clean/Hot",
        juce::StringArray{"Clean", "Hot"},
        0));

    layout.add(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID{ParamIDs::midCut, 2}, "Mid Cut", false));
    return layout;
}

void Tweaker40AudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    controlMapper_.prepare(sampleRate);
    controlMapper_.snapTo(readParameterSnapshot());
    const double safeRate = (std::isfinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 44100.0;
    const std::size_t safeBlockSize = samplesPerBlock > 0 ? static_cast<std::size_t>(samplesPerBlock) : 0;
    safetyMonitor_.prepare(safeRate, safeBlockSize);
#ifdef TWEAKER40_MATH_PLUGIN
    ampEngine_.prepare(safeRate, mathControls(controlMapper_.controls()));
    setLatencySamples(tweaker40::math::MathAmp::latencySamples);
#else
    (void)ampEngine_.prepare(safeRate, circuitControls(controlMapper_.controls()));
#endif
    publishEditorTelemetry();
}

#ifndef TWEAKER40_MATH_PLUGIN
tweaker40::amp::Tweaker40AmpControls Tweaker40AudioProcessor::circuitControls(
    const PreampMappedControls& mapped) const noexcept
{
    auto controls = PreampControlMapper::toAmpControls(
        mapped, {}, {}, inputScaleVolts_.load(std::memory_order_relaxed),
        outputScale_.load(std::memory_order_relaxed));
    if (useReferenceCalibration_.load(std::memory_order_relaxed)) {
        const auto mode = 2 * static_cast<std::size_t>(mapped.voicing) + mapped.hot;
        const auto& scale = tweaker40::amp::kReferenceCalibration[mode];
        controls.inputScaleVolts *= scale[0];
        controls.outputScale *= scale[1];
    }
    return controls;
}
#endif

void Tweaker40AudioProcessor::releaseResources()
{
    controlMapper_.reset();
    safetyMonitor_.reset();
#ifndef TWEAKER40_MATH_PLUGIN
    if (ampEngine_.isPrepared())
        (void)ampEngine_.resetToDc();
#endif
    publishEditorTelemetry();
}

void Tweaker40AudioProcessor::publishEditorTelemetry() noexcept
{
#ifndef TWEAKER40_MATH_PLUGIN
    editorBPlusOtCtVolts_.store(
        ampEngine_.isPrepared() ? ampEngine_.powerAmp().bPlusOtCtVolts() : 0.0,
        std::memory_order_relaxed);
#endif
    editorCpuLoadPercent_.store(safetyMonitor_.lastMetrics().cpuLoadPercent, std::memory_order_relaxed);
    editorOverruns_.store(safetyMonitor_.overrunCount(), std::memory_order_relaxed);
}

Tweaker40AudioProcessor::EditorTelemetry Tweaker40AudioProcessor::editorTelemetry() const noexcept
{
    return {editorBPlusOtCtVolts_.load(std::memory_order_relaxed),
            editorCpuLoadPercent_.load(std::memory_order_relaxed),
            editorOverruns_.load(std::memory_order_relaxed)};
}

RawParameterSnapshot Tweaker40AudioProcessor::readParameterSnapshot() const noexcept
{
    const auto loadOr = [](const std::atomic<float>* ptr, float fallback) noexcept {
        return ptr != nullptr ? ptr->load(std::memory_order_relaxed) : fallback;
    };

    return RawParameterSnapshot{
        .gain = loadOr(paramPointers_.gain, 0.5f),
        .master = loadOr(paramPointers_.master, 0.5f),
        .bass = loadOr(paramPointers_.bass, 0.5f),
        .mid = loadOr(paramPointers_.mid, 0.5f),
        .treble = loadOr(paramPointers_.treble, 0.5f),
        .tight = loadOr(paramPointers_.tight, 0.0f),
        .bright = loadOr(paramPointers_.bright, 0.0f),
        .deep = loadOr(paramPointers_.deep, 0.0f),
        .vintageModern = loadOr(paramPointers_.vintageModern, 0.0f),
        .voicing = loadOr(paramPointers_.voicing, 0.0f),
        .cleanHot = loadOr(paramPointers_.cleanHot, 0.0f),
        .midCut = loadOr(paramPointers_.midCut, 0.0f),
    };
}

bool Tweaker40AudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto& mainOut = layouts.getMainOutputChannelSet();
    if (mainOut != juce::AudioChannelSet::mono() && mainOut != juce::AudioChannelSet::stereo())
        return false;

    const auto& mainIn = layouts.getMainInputChannelSet();
    return mainIn == mainOut
        || (mainIn == juce::AudioChannelSet::mono() && mainOut == juce::AudioChannelSet::stereo());
}

void Tweaker40AudioProcessor::processBlock(juce::AudioBuffer<float>& buffer,
                                           juce::MidiBuffer& midiMessages)
{
    juce::ignoreUnused(midiMessages);
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    const int numChannels = buffer.getNumChannels();
    if (numSamples <= 0 || numChannels <= 0)
        return;

    const int numInputChannels = juce::jmin(getTotalNumInputChannels(), numChannels);
    const int numOutputChannels = juce::jmin(getTotalNumOutputChannels(), numChannels);

#ifdef TWEAKER40_MATH_PLUGIN
    safetyMonitor_.beginBlock(static_cast<std::size_t>(numSamples));
    ampEngine_.setControls(mathControls(PreampControlMapper::mapImmediate(readParameterSnapshot())));
#else
    const auto& mapped = controlMapper_.update(readParameterSnapshot(), numSamples);

    if (!circuitEngineEnabled())
    {
        DspPassthroughStub::process(buffer.getArrayOfWritePointers(), numInputChannels, numSamples);

        int clearedFromChannel = numInputChannels;
        if (numInputChannels == 1 && numOutputChannels == 2)
        {
            const float* monoIn = buffer.getReadPointer(0);
            float* rightOut = buffer.getWritePointer(1);
            for (int i = 0; i < numSamples; ++i)
                rightOut[i] = monoIn[i];
            clearedFromChannel = 2;
        }

        for (int ch = clearedFromChannel; ch < numOutputChannels; ++ch)
            buffer.clear(ch, 0, numSamples);
        return;
    }

    safetyMonitor_.beginBlock(static_cast<std::size_t>(numSamples));

    auto ampControls = circuitControls(mapped);
    ampControls.fxLoop.bPlusPiVolts = ampEngine_.powerAmp().bPlusPiVolts();
    (void)ampEngine_.setControls(ampControls);
#endif

    const float* in0 = numInputChannels > 0 ? buffer.getReadPointer(0) : nullptr;
    const float* in1 = numInputChannels > 1 ? buffer.getReadPointer(1) : nullptr;
    float* const* outChannels = buffer.getArrayOfWritePointers();

    std::size_t nonFiniteOutputs = 0;
    for (int i = 0; i < numSamples; ++i)
    {
        double monoIn = 0.0;
        if (numInputChannels == 1 && in0 != nullptr)
        {
            monoIn = std::isfinite(in0[i]) ? static_cast<double>(in0[i]) : 0.0;
        }
        else if (numInputChannels >= 2 && in0 != nullptr && in1 != nullptr)
        {
            const double d0 = std::isfinite(in0[i]) ? static_cast<double>(in0[i]) : 0.0;
            const double d1 = std::isfinite(in1[i]) ? static_cast<double>(in1[i]) : 0.0;
            monoIn = 0.5 * (d0 + d1);
        }

#ifdef TWEAKER40_MATH_PLUGIN
        const double ampOut = ampEngine_.process(monoIn);
        if (!std::isfinite(ampOut))
            ++nonFiniteOutputs;
#else
        double ampOut = 0.0;
        const auto status = ampEngine_.processSample(monoIn, ampOut);
        if (status == tweaker40::circuit::SolveStatus::NonFinite || !std::isfinite(ampOut))
            ++nonFiniteOutputs;
#endif
        const float outSample = std::isfinite(ampOut) ? static_cast<float>(ampOut) : 0.0f;

        for (int ch = 0; ch < numOutputChannels; ++ch)
        {
            if (outChannels[ch] != nullptr)
                outChannels[ch][i] = outSample;
        }
    }

    safetyMonitor_.endBlock(nonFiniteOutputs);
    publishEditorTelemetry();
}

juce::AudioProcessorEditor* Tweaker40AudioProcessor::createEditor()
{
    return new tweaker40::ui::Tweaker40Editor(*this);
}

bool Tweaker40AudioProcessor::hasEditor() const
{
    return true;
}

const juce::String Tweaker40AudioProcessor::getName() const
{
#ifdef JucePlugin_Name
    return JucePlugin_Name;
#else
    return "Tweaker 40";
#endif
}

bool Tweaker40AudioProcessor::acceptsMidi() const
{
    return false;
}

bool Tweaker40AudioProcessor::producesMidi() const
{
    return false;
}

bool Tweaker40AudioProcessor::isMidiEffect() const
{
    return false;
}

double Tweaker40AudioProcessor::getTailLengthSeconds() const
{
    return 0.0;
}

int Tweaker40AudioProcessor::getNumPrograms()
{
    return static_cast<int>(kFactoryPresets.size());
}

int Tweaker40AudioProcessor::getCurrentProgram()
{
    return currentProgram_;
}

void Tweaker40AudioProcessor::setCurrentProgram(int index)
{
    if (index < 0 || index >= getNumPrograms())
        return;

    currentProgram_ = index;
    const auto& preset = kFactoryPresets[static_cast<std::size_t>(index)];
    const auto setParam = [this](const char* id, float value) {
        if (auto* param = apvts_.getParameter(id))
            param->setValueNotifyingHost(param->convertTo0to1(value));
    };

    setParam(ParamIDs::gain, preset.gain);
    setParam(ParamIDs::master, preset.master);
    setParam(ParamIDs::bass, preset.bass);
    setParam(ParamIDs::mid, preset.mid);
    setParam(ParamIDs::treble, preset.treble);
    setParam(ParamIDs::tight, preset.tight ? 1.0f : 0.0f);
    setParam(ParamIDs::bright, preset.bright ? 1.0f : 0.0f);
    setParam(ParamIDs::deep, preset.deep ? 1.0f : 0.0f);
    setParam(ParamIDs::vintageModern, preset.modern ? 1.0f : 0.0f);
    setParam(ParamIDs::voicing, static_cast<float>(preset.voicing));
    setParam(ParamIDs::cleanHot, preset.hot ? 1.0f : 0.0f);
    // Existing reference presets were fitted with both switches engaged together.
    setParam(ParamIDs::midCut, preset.modern ? 1.0f : 0.0f);
}

const juce::String Tweaker40AudioProcessor::getProgramName(int index)
{
    if (index < 0 || index >= getNumPrograms())
        return {};
    return kFactoryPresets[static_cast<std::size_t>(index)].name;
}

void Tweaker40AudioProcessor::changeProgramName(int index, const juce::String& newName)
{
    juce::ignoreUnused(index, newName);
}

void Tweaker40AudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    const auto state = apvts_.copyState();
    if (const auto xml = state.createXml()) {
        xml->setAttribute("currentProgram", currentProgram_);
        copyXmlToBinary(*xml, destData);
    }
}

void Tweaker40AudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0)
        return;

    const auto xml = getXmlFromBinary(data, sizeInBytes);
    if (xml == nullptr || !xml->hasTagName(apvts_.state.getType()))
        return;

    const int restoredProgram = xml->getIntAttribute("currentProgram", 0);
    if (restoredProgram >= 0 && restoredProgram < getNumPrograms())
        currentProgram_ = restoredProgram;
    auto state = juce::ValueTree::fromXml(*xml);
    if (!state.getChildWithProperty("id", ParamIDs::midCut).isValid()) {
        const auto modern = state.getChildWithProperty("id", ParamIDs::vintageModern);
        juce::ValueTree midCut("PARAM");
        midCut.setProperty("id", ParamIDs::midCut, nullptr);
        midCut.setProperty("value", modern.getProperty("value", 0.0f), nullptr);
        state.appendChild(midCut, nullptr);
    }
    apvts_.replaceState(state);
}

} // namespace tweaker40::plugin

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    auto processor = std::make_unique<tweaker40::plugin::Tweaker40AudioProcessor>();
#ifndef TWEAKER40_MATH_PLUGIN
    processor->setEngineCalibration(
        tweaker40::plugin::kFactoryCircuitInputScaleVolts,
        tweaker40::plugin::kFactoryCircuitOutputScale);
    processor->setCircuitEngineEnabled(true);
#endif
    return processor.release();
}
