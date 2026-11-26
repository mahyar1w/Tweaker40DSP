#include "Amp/ReferenceCalibration.h"
#include "DspPassthroughStub.h"
#include "PreampControlMapper.h"
#include "PluginProcessor.h"
#include "UI/Tweaker40Editor.h"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <thread>

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define TWEAKER40_HAS_MALLINFO2 1
#else
#define TWEAKER40_HAS_MALLINFO2 0
#endif

namespace {

using tweaker40::plugin::DspPassthroughStub;
using tweaker40::plugin::PreampControlMapper;
using tweaker40::plugin::PreampMappedControls;
using tweaker40::plugin::RawParameterSnapshot;
using tweaker40::plugin::Tweaker40AudioProcessor;
using tweaker40::plugin::VoicingMode;
namespace ParamIDs = tweaker40::plugin::ParamIDs;

bool gFailed = false;

void require(bool condition, const char* message)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << message << '\n';
        gFailed = true;
    }
}

bool bitsEqual(float a, float b) noexcept
{
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void testDspStub()
{
    std::array<float, 6> left{0.0f, -0.0f, 0.25f, -0.75f,
                              std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()};
    std::array<float, 6> right{1.0f, -1.0f, -std::numeric_limits<float>::infinity(),
                               0.125f, std::numeric_limits<float>::signaling_NaN(), -0.5f};
    const std::array<float, 6> leftExpected{0.0f, -0.0f, 0.25f, -0.75f, 0.0f, 0.0f};
    const std::array<float, 6> rightExpected{1.0f, -1.0f, 0.0f, 0.125f, 0.0f, -0.5f};

    std::array<float*, 2> ptrs{left.data(), right.data()};
    DspPassthroughStub::process(ptrs.data(), 2, 6);

    for (std::size_t i = 0; i < 6; ++i)
    {
        require(std::isfinite(left[i]) && bitsEqual(left[i], leftExpected[i]),
                "stub left pass-through / NaN sanitization");
        require(std::isfinite(right[i]) && bitsEqual(right[i], rightExpected[i]),
                "stub right pass-through / NaN sanitization");
    }

    // Null / empty edge cases must not crash.
    std::array<float*, 2> partialPtrs{nullptr, right.data()};
    DspPassthroughStub::process(nullptr, 2, 6);
    DspPassthroughStub::process(ptrs.data(), 0, 6);
    DspPassthroughStub::process(ptrs.data(), 2, 0);
    DspPassthroughStub::process(partialPtrs.data(), 2, 6);
}

void testParameterLayout()
{
    Tweaker40AudioProcessor proc;

    const std::array<const char*, 12> expectedIDs{
        ParamIDs::gain,
        ParamIDs::master,
        ParamIDs::bass,
        ParamIDs::mid,
        ParamIDs::treble,
        ParamIDs::tight,
        ParamIDs::bright,
        ParamIDs::deep,
        ParamIDs::vintageModern,
        ParamIDs::voicing,
        ParamIDs::cleanHot,
        ParamIDs::midCut,
    };

    require(proc.getParameters().size() == static_cast<int>(expectedIDs.size()),
            "exact parameter count (12)");

    for (const char* id : expectedIDs)
    {
        require(proc.apvts().getParameter(id) != nullptr, id);
        require(proc.apvts().getRawParameterValue(id) != nullptr, id);
    }

    const auto* voicingParam = dynamic_cast<const juce::AudioParameterChoice*>(
        proc.apvts().getParameter(ParamIDs::voicing));
    require(voicingParam != nullptr && voicingParam->choices == juce::StringArray{"USA", "AC", "BRIT"},
            "voicing parameter choices");

    const auto* vintageModernParam = dynamic_cast<const juce::AudioParameterChoice*>(
        proc.apvts().getParameter(ParamIDs::vintageModern));
    require(vintageModernParam != nullptr
                && vintageModernParam->choices == juce::StringArray{"Vintage", "Modern"},
            "vintage_modern parameter choices");

    const auto* cleanHotParam = dynamic_cast<const juce::AudioParameterChoice*>(
        proc.apvts().getParameter(ParamIDs::cleanHot));
    require(cleanHotParam != nullptr
                && cleanHotParam->choices == juce::StringArray{"Clean", "Hot"},
            "clean_hot parameter choices");
}

void testProcessorPassthroughAndSanitization()
{
    Tweaker40AudioProcessor proc;
    require(!proc.circuitEngineEnabled(), "circuitEngineEnabled defaults to false");
    require(proc.hasEditor(), "processor reports editor support");
    require(!proc.acceptsMidi() && !proc.producesMidi() && !proc.isMidiEffect(),
            "processor MIDI flags false");
    require(std::abs(proc.getTailLengthSeconds()) < 1.0e-12, "tail length zero");

    proc.setPlayConfigDetails(2, 2, 48000.0, 64);
    proc.prepareToPlay(48000.0, 64);

    juce::AudioBuffer<float> buffer(2, 8);
    juce::MidiBuffer midi;

    const std::array<float, 8> ch0In{
        0.0f, 0.1f, -0.35f, 0.99f,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -0.125f,
    };
    const std::array<float, 8> ch1In{
        -0.5f, 0.5f,
        std::numeric_limits<float>::signaling_NaN(),
        0.25f, -0.0f,
        std::numeric_limits<float>::infinity(),
        0.75f,
        std::numeric_limits<float>::quiet_NaN(),
    };
    const std::array<float, 8> ch0Exp{0.0f, 0.1f, -0.35f, 0.99f, 0.0f, 0.0f, 0.0f, -0.125f};
    const std::array<float, 8> ch1Exp{-0.5f, 0.5f, 0.0f, 0.25f, -0.0f, 0.0f, 0.75f, 0.0f};

    for (int i = 0; i < 8; ++i)
    {
        buffer.setSample(0, i, ch0In[static_cast<std::size_t>(i)]);
        buffer.setSample(1, i, ch1In[static_cast<std::size_t>(i)]);
    }

    proc.processBlock(buffer, midi);

    for (int i = 0; i < 8; ++i)
    {
        const float out0 = buffer.getSample(0, i);
        const float out1 = buffer.getSample(1, i);
        require(std::isfinite(out0) && bitsEqual(out0, ch0Exp[static_cast<std::size_t>(i)]),
                "processBlock ch0 bit-exact / finite");
        require(std::isfinite(out1) && bitsEqual(out1, ch1Exp[static_cast<std::size_t>(i)]),
                "processBlock ch1 bit-exact / finite");
    }

    proc.releaseResources();

    const juce::AudioProcessor::BusesLayout monoLayout{
        {juce::AudioChannelSet::mono()}, {juce::AudioChannelSet::mono()}};
    const juce::AudioProcessor::BusesLayout stereoLayout{
        {juce::AudioChannelSet::stereo()}, {juce::AudioChannelSet::stereo()}};
    const juce::AudioProcessor::BusesLayout monoToStereoLayout{
        {juce::AudioChannelSet::mono()}, {juce::AudioChannelSet::stereo()}};
    const juce::AudioProcessor::BusesLayout surroundLayout{
        {juce::AudioChannelSet::quadraphonic()}, {juce::AudioChannelSet::quadraphonic()}};
    require(proc.isBusesLayoutSupported(monoLayout), "supports mono->mono");
    require(proc.isBusesLayoutSupported(stereoLayout), "supports stereo->stereo");
    require(proc.isBusesLayoutSupported(monoToStereoLayout), "supports mono->stereo");
    require(!proc.isBusesLayoutSupported(surroundLayout), "rejects 4ch surround");

    proc.setPlayConfigDetails(1, 2, 44100.0, 4);
    proc.prepareToPlay(44100.0, 4);
    juce::AudioBuffer<float> monoStereoBuf(2, 4);
    monoStereoBuf.setSample(0, 0, 0.25f);
    monoStereoBuf.setSample(0, 1, std::numeric_limits<float>::quiet_NaN());
    monoStereoBuf.setSample(0, 2, -0.5f);
    monoStereoBuf.setSample(0, 3, 0.75f);
    monoStereoBuf.clear(1, 0, 4);
    proc.processBlock(monoStereoBuf, midi);
    const std::array<float, 4> msExpected{0.25f, 0.0f, -0.5f, 0.75f};
    for (int i = 0; i < 4; ++i)
    {
        const auto idx = static_cast<std::size_t>(i);
        require(bitsEqual(monoStereoBuf.getSample(0, i), msExpected[idx])
                    && bitsEqual(monoStereoBuf.getSample(1, i), msExpected[idx]),
                "mono->stereo pass-through and NaN containment");
    }
    proc.releaseResources();
}

void testStateRoundTrip()
{
    juce::MemoryBlock savedState;
    {
        Tweaker40AudioProcessor writer;
        auto setNorm = [&](const char* id, float normalisedValue) {
            auto* param = writer.apvts().getParameter(id);
            require(param != nullptr, "parameter present for state write");
            if (param != nullptr)
                param->setValueNotifyingHost(normalisedValue);
        };

        setNorm(ParamIDs::gain, 0.81f);
        setNorm(ParamIDs::master, 0.23f);
        setNorm(ParamIDs::bass, 0.67f);
        setNorm(ParamIDs::mid, 0.19f);
        setNorm(ParamIDs::treble, 0.92f);
        setNorm(ParamIDs::tight, 1.0f);
        setNorm(ParamIDs::bright, 1.0f);
        setNorm(ParamIDs::deep, 1.0f);
        setNorm(ParamIDs::vintageModern, 1.0f);
        setNorm(ParamIDs::voicing, 1.0f);
        setNorm(ParamIDs::cleanHot, 1.0f);

        writer.getStateInformation(savedState);
        require(savedState.getSize() > 0, "saved state non-empty");
    }

    {
        Tweaker40AudioProcessor reader;
        reader.setStateInformation(savedState.getData(), static_cast<int>(savedState.getSize()));

        auto expectRaw = [&](const char* id, float expected) {
            const auto* raw = reader.apvts().getRawParameterValue(id);
            require(raw != nullptr && std::abs(raw->load() - expected) < 1.0e-5f, id);
        };

        expectRaw(ParamIDs::gain, 0.81f);
        expectRaw(ParamIDs::master, 0.23f);
        expectRaw(ParamIDs::bass, 0.67f);
        expectRaw(ParamIDs::mid, 0.19f);
        expectRaw(ParamIDs::treble, 0.92f);
        expectRaw(ParamIDs::tight, 1.0f);
        expectRaw(ParamIDs::bright, 1.0f);
        expectRaw(ParamIDs::deep, 1.0f);
        expectRaw(ParamIDs::vintageModern, 1.0f);
        expectRaw(ParamIDs::voicing, 2.0f);
        expectRaw(ParamIDs::cleanHot, 1.0f);

        // Corrupted or empty state payloads must be ignored without overwriting valid state.
        const char badPayload[] = "not-valid-xml-state";
        reader.setStateInformation(nullptr, 0);
        reader.setStateInformation(badPayload, static_cast<int>(sizeof(badPayload)));
        expectRaw(ParamIDs::gain, 0.81f);
        expectRaw(ParamIDs::voicing, 2.0f);

        reader.prepareToPlay(48000.0, 64);
        const auto& restored = reader.controlMapper().controls();
        require(std::abs(restored.gain - 0.81) < 1.0e-5, "restored mapped gain");
        require(std::abs(restored.master - 0.23) < 1.0e-5, "restored mapped master");
        require(std::abs(restored.bass - 0.67) < 1.0e-5, "restored mapped bass");
        require(std::abs(restored.mid - 0.19) < 1.0e-5, "restored mapped mid");
        require(std::abs(restored.treble - 0.92) < 1.0e-5, "restored mapped treble");
        require(restored.tight && restored.deep && !restored.effectiveTight && restored.tightDeepConflict,
                "restored tight/deep priority conflict");
        require(restored.bright, "restored bright");
        require(restored.modern && !restored.midCutEq, "restored Modern independently of Mid Cut");
        require(restored.voicing == VoicingMode::BRIT, "restored BRIT voicing");
        require(restored.hot && !restored.rl3Energized && restored.rl2Energized,
                "restored Hot RL3/RL2 state");
        auto xml = juce::AudioProcessor::getXmlFromBinary(savedState.getData(), static_cast<int>(savedState.getSize()));
        for (auto* child : xml->getChildIterator()) {
            if (child->getStringAttribute("id") == ParamIDs::midCut) {
                xml->removeChildElement(child, true);
                break;
            }
        }
        juce::MemoryBlock legacyState;
        juce::AudioProcessor::copyXmlToBinary(*xml, legacyState);
        reader.setStateInformation(legacyState.getData(), static_cast<int>(legacyState.getSize()));
        expectRaw(ParamIDs::midCut, 1.0f);

        reader.releaseResources();
    }
}

void testFactoryProcessesCircuitAudio()
{
    std::unique_ptr<juce::AudioProcessor> factoryProc(createPluginFilter());
    auto* proc = dynamic_cast<Tweaker40AudioProcessor*>(factoryProc.get());
    require(proc != nullptr && proc->circuitEngineEnabled(), "factory enables the circuit");
    if (proc == nullptr)
        return;

    require(proc->getNumPrograms() == 7, "factory exposes 7 presets (Default + 6 AIDA-X)");
    require(proc->getProgramName(0) == "Default (Noon)", "preset 0 name");
    require(proc->getProgramName(6) == "British Lead (AIDA-X)", "preset 6 name");

    constexpr int blockSize = 128;
    proc->setPlayConfigDetails(2, 2, 48000.0, blockSize);
    juce::AudioBuffer<float> buffer(2, blockSize);
    juce::MidiBuffer midi;
    const auto run = [&](float hot) {
        proc->apvts().getParameter(ParamIDs::cleanHot)->setValueNotifyingHost(hot);
        proc->prepareToPlay(48000.0, blockSize);
        const auto& controls = proc->ampEngine().controls();
        require(std::abs(controls.inputScaleVolts - 0.30) < 1e-12
                    && std::abs(controls.outputScale - 0.070) < 1e-12,
                "factory uses one uniform global calibration independent of mode");
        for (int b = 0; b < 16; ++b)
        {
            for (int i = 0; i < blockSize; ++i)
            {
                const auto t = static_cast<double>(b * blockSize + i) / 48000.0;
                const float x = static_cast<float>(0.2 * std::sin(2.0 * std::numbers::pi * 220.0 * t));
                buffer.setSample(0, i, x);
                buffer.setSample(1, i, x);
            }
            proc->processBlock(buffer, midi);
        }
        return buffer.getRMSLevel(0, 0, blockSize);
    };
    const float cleanRms = run(0.0f);
    const float hotRms = run(1.0f);
    require(cleanRms > 0.0f && hotRms > cleanRms * 1.2f, "factory audio responds to Clean/Hot");

    // Switching across all 7 presets updates only the 11 APVTS parameters and yields finite audio.
    for (int p = 0; p < proc->getNumPrograms(); ++p)
    {
        proc->setCurrentProgram(p);
        require(proc->getCurrentProgram() == p, "setCurrentProgram updates currentProgram");
        proc->prepareToPlay(48000.0, blockSize);
        require(std::abs(proc->ampEngine().controls().inputScaleVolts - 0.30) < 1e-12
                    && std::abs(proc->ampEngine().controls().outputScale - 0.070) < 1e-12,
                "preset switch does not alter global calibration");
        for (int i = 0; i < blockSize; ++i)
        {
            const float x = static_cast<float>(0.15 * std::sin(2.0 * std::numbers::pi * 220.0 * i / 48000.0));
            buffer.setSample(0, i, x);
            buffer.setSample(1, i, x);
        }
        proc->processBlock(buffer, midi);
        require(buffer.getRMSLevel(0, 0, blockSize) > 0.0f, "preset produces non-zero audio");
    }
    // Check British Lead preset set voicing == 2 (BRIT) and cleanHot == 1 (Hot).
    require(std::lround(proc->apvts().getRawParameterValue(ParamIDs::voicing)->load()) == 2,
            "British Lead preset sets BRIT voicing");
    require(proc->apvts().getRawParameterValue(ParamIDs::cleanHot)->load() > 0.5f,
            "British Lead preset sets Hot mode");

    proc->setEngineCalibration(0.20, 0.04);
    proc->prepareToPlay(48000.0, blockSize);
    require(std::abs(proc->ampEngine().controls().inputScaleVolts - 0.20) < 1e-12
                && std::abs(proc->ampEngine().controls().outputScale - 0.04) < 1e-12,
            "explicit calibration overrides factory global scaling");
    proc->releaseResources();
}

void testPreampControlMapperTruthTablesAndSmoothing()
{
    static_assert(noexcept(PreampControlMapper::mapImmediate(RawParameterSnapshot{})));
    PreampControlMapper mapper;
    static_assert(noexcept(mapper.prepare(48000.0, 0.015)));
    static_assert(noexcept(mapper.snapTo(RawParameterSnapshot{})));
    static_assert(noexcept(mapper.update(RawParameterSnapshot{}, 64)));
    static_assert(noexcept(mapper.reset()));

    // Voicing SW6 truth table + clamping / NaN safety.
    {
        RawParameterSnapshot s;
        s.voicing = 0.0f;
        require(PreampControlMapper::mapImmediate(s).voicing == VoicingMode::USA, "voicing USA");
        s.voicing = 1.0f;
        require(PreampControlMapper::mapImmediate(s).voicing == VoicingMode::AC, "voicing AC");
        s.voicing = 2.0f;
        require(PreampControlMapper::mapImmediate(s).voicing == VoicingMode::BRIT, "voicing BRIT");
        s.voicing = 9.0f;
        require(PreampControlMapper::mapImmediate(s).voicing == VoicingMode::BRIT, "voicing upper clamp");
        s.voicing = -2.0f;
        require(PreampControlMapper::mapImmediate(s).voicing == VoicingMode::USA, "voicing lower clamp");
        s.voicing = std::numeric_limits<float>::quiet_NaN();
        require(PreampControlMapper::mapImmediate(s).voicing == VoicingMode::USA, "voicing NaN fallback");
    }

    // RL3 + RL2 Clean/Hot truth table (note RL3 is energized in CLEAN, de-energized in HOT).
    {
        RawParameterSnapshot s;
        s.cleanHot = 0.0f;
        auto clean = PreampControlMapper::mapImmediate(s);
        require(!clean.hot && clean.rl3Energized && !clean.rl2Energized, "Clean RL3/RL2 state");

        s.cleanHot = 1.0f;
        auto hot = PreampControlMapper::mapImmediate(s);
        require(hot.hot && !hot.rl3Energized && hot.rl2Energized, "Hot RL3/RL2 state");
    }

    // SW5 Tight vs Deep explicit priority (deep overrides tight).
    {
        RawParameterSnapshot s;
        s.tight = 0.0f;
        s.deep = 0.0f;
        auto neither = PreampControlMapper::mapImmediate(s);
        require(!neither.effectiveTight && !neither.tightDeepConflict, "SW5 default DEEP");

        s.tight = 1.0f;
        s.deep = 0.0f;
        auto tightOnly = PreampControlMapper::mapImmediate(s);
        require(tightOnly.effectiveTight && !tightOnly.tightDeepConflict, "SW5 TIGHT active");

        s.tight = 0.0f;
        s.deep = 1.0f;
        auto deepOnly = PreampControlMapper::mapImmediate(s);
        require(!deepOnly.effectiveTight && !deepOnly.tightDeepConflict, "SW5 DEEP active");

        s.tight = 1.0f;
        s.deep = 1.0f;
        auto both = PreampControlMapper::mapImmediate(s);
        require(both.tight && both.deep && !both.effectiveTight && both.tightDeepConflict,
                "SW5 conflict resolved in favor of DEEP");
    }

    // SW4 Bright and PRE2 RL1 / POWER RL2 Vintage/Modern + pot sanitization.
    {
        RawParameterSnapshot s;
        s.bright = 1.0f;
        s.vintageModern = 1.0f;
        s.gain = 1.5f;
        s.master = -0.2f;
        s.bass = std::numeric_limits<float>::quiet_NaN();
        s.mid = std::numeric_limits<float>::infinity();
        s.treble = 0.75f;
        const auto m = PreampControlMapper::mapImmediate(s);
        require(m.bright, "SW4 Bright active");
        require(m.modern && !m.midCutEq, "Modern drives only POWER RL2");
        s.vintageModern = 0.0f;
        s.midCut = 1.0f;
        const auto cut = PreampControlMapper::mapImmediate(s);
        require(!cut.modern && cut.midCutEq, "Mid Cut drives only PRE2 RL1");
        require(std::abs(m.gain - 1.0) < 1.0e-12 && std::abs(m.master - 0.0) < 1.0e-12,
                "pot clamp [0, 1]");
        require(std::abs(m.bass - 0.5) < 1.0e-12 && std::abs(m.mid - 0.5) < 1.0e-12,
                "non-finite pot fallback 0.5");
        require(std::abs(m.treble - 0.75) < 1.0e-12, "valid pot preserved");
    }

    // One-pole smoothing convergence & block-size invariance.
    {
        PreampControlMapper blockMapper;
        PreampControlMapper sampleMapper;
        blockMapper.prepare(48000.0, 0.015);
        sampleMapper.prepare(48000.0, 0.015);

        RawParameterSnapshot initSnap{};
        initSnap.gain = 0.0f;
        initSnap.treble = 1.0f;
        blockMapper.snapTo(initSnap);
        sampleMapper.snapTo(initSnap);

        RawParameterSnapshot targetSnap{};
        targetSnap.gain = 1.0f;
        targetSnap.treble = 0.25f;
        targetSnap.voicing = 1.0f; // AC

        blockMapper.update(targetSnap, 64);
        for (int i = 0; i < 64; ++i)
            sampleMapper.update(targetSnap, 1);

        require(blockMapper.controls().voicing == VoicingMode::AC, "switch applies immediately");
        require(std::abs(blockMapper.controls().gain - sampleMapper.controls().gain) < 1.0e-12,
                "block vs per-sample smoothing equivalence (gain)");
        require(std::abs(blockMapper.controls().treble - sampleMapper.controls().treble) < 1.0e-12,
                "block vs per-sample smoothing equivalence (treble)");
        require(blockMapper.controls().gain > 0.0 && blockMapper.controls().gain < 0.2,
                "gain partially smoothed after 64 samples");

        for (int b = 0; b < 150; ++b)
            blockMapper.update(targetSnap, 64);
        require(std::abs(blockMapper.controls().gain - 1.0) < 1.0e-4,
                "smoothed gain converges within < 1e-4");
        require(std::abs(blockMapper.controls().treble - 0.25) < 1.0e-4,
                "smoothed treble converges within < 1e-4");
    }
}

void testProcessBlockParameterUpdateAndZeroAlloc()
{
    Tweaker40AudioProcessor proc;
    proc.setPlayConfigDetails(2, 2, 48000.0, 64);
    proc.prepareToPlay(48000.0, 64);

    juce::AudioBuffer<float> buffer(2, 64);
    juce::MidiBuffer midi;

    auto setParamNorm = [&](const char* id, float norm) {
        auto* param = proc.apvts().getParameter(id);
        require(param != nullptr, "param exists for live update");
        if (param != nullptr)
            param->setValueNotifyingHost(norm);
    };

    // Warm up one block before measuring heap deltas.
    buffer.clear();
    proc.processBlock(buffer, midi);

    setParamNorm(ParamIDs::gain, 0.9f);
    setParamNorm(ParamIDs::master, 0.25f);
    setParamNorm(ParamIDs::bass, 0.1f);
    setParamNorm(ParamIDs::mid, 0.8f);
    setParamNorm(ParamIDs::treble, 0.6f);
    setParamNorm(ParamIDs::tight, 1.0f);
    setParamNorm(ParamIDs::deep, 0.0f);
    setParamNorm(ParamIDs::bright, 1.0f);
    setParamNorm(ParamIDs::vintageModern, 1.0f);
    setParamNorm(ParamIDs::voicing, 0.5f); // AC (index 1 of {USA, AC, BRIT})
    setParamNorm(ParamIDs::cleanHot, 1.0f);

    // Measure zero heap allocations in processBlock across 200 blocks while pots converge.
#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    for (int block = 0; block < 200; ++block)
    {
        for (int ch = 0; ch < 2; ++ch)
        {
            for (int i = 0; i < 64; ++i)
                buffer.setSample(ch, i, 0.25f);
        }
        proc.processBlock(buffer, midi);
        require(bitsEqual(buffer.getSample(0, 0), 0.25f) && bitsEqual(buffer.getSample(1, 63), 0.25f),
                "pass-through audio preserved while mapper updates");
    }
#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    require(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd,
            "processBlock performs zero heap allocations");
#endif

    const auto& mapped = proc.controlMapper().controls();
    require(std::abs(mapped.gain - 0.9) < 1.0e-4, "processBlock smoothed gain converged");
    require(std::abs(mapped.master - 0.25) < 1.0e-4, "processBlock smoothed master converged");
    require(std::abs(mapped.bass - 0.1) < 1.0e-4, "processBlock smoothed bass converged");
    require(std::abs(mapped.mid - 0.8) < 1.0e-4, "processBlock smoothed mid converged");
    require(std::abs(mapped.treble - 0.6) < 1.0e-4, "processBlock smoothed treble converged");
    require(mapped.effectiveTight && !mapped.tightDeepConflict, "processBlock SW5 Tight");
    require(mapped.bright, "processBlock SW4 Bright");
    require(mapped.modern && !mapped.midCutEq, "processBlock Modern without Mid Cut");
    require(mapped.voicing == VoicingMode::AC, "processBlock SW6 AC");
    require(mapped.hot && !mapped.rl3Energized && mapped.rl2Energized, "processBlock Hot RL3/RL2");

    proc.releaseResources();
}

void testToAmpControlsMapping()
{
    static_assert(noexcept(PreampControlMapper::toAmpControls(PreampMappedControls{})));

    RawParameterSnapshot snap{};
    snap.gain = 0.72f;
    snap.master = 0.41f;
    snap.bass = 0.63f;
    snap.mid = 0.28f;
    snap.treble = 0.84f;
    snap.tight = 1.0f;
    snap.deep = 1.0f;
    snap.bright = 1.0f;
    snap.vintageModern = 1.0f;
    snap.midCut = 1.0f;
    snap.voicing = 2.0f; // BRIT
    snap.cleanHot = 1.0f;

    const auto mapped = PreampControlMapper::mapImmediate(snap);
    tweaker40::amp::FxLoopControls fx{};
    fx.loopActive = true;
    fx.level = tweaker40::amp::FxLoopLevel::Line;
    tweaker40::amp::PowerAmpControls pwr{};
    pwr.impedanceTap = tweaker40::amp::ImpedanceTap::Ohms16;

    const auto ampCtrl = PreampControlMapper::toAmpControls(mapped, fx, pwr, 0.5, 0.25);
    require(std::abs(ampCtrl.preamp.gain - 0.72) < 1.0e-6, "toAmpControls gain");
    require(std::abs(ampCtrl.preamp.master - 0.41) < 1.0e-6, "toAmpControls master");
    require(std::abs(ampCtrl.preamp.bass - 0.63) < 1.0e-6, "toAmpControls bass");
    require(std::abs(ampCtrl.preamp.mid - 0.28) < 1.0e-6, "toAmpControls mid");
    require(std::abs(ampCtrl.preamp.treble - 0.84) < 1.0e-6, "toAmpControls treble");
    require(ampCtrl.preamp.tight && ampCtrl.preamp.deep, "toAmpControls tight/deep preserved");
    require(ampCtrl.preamp.bright && ampCtrl.preamp.hot && ampCtrl.preamp.midCutEq,
            "toAmpControls bright/hot/midCutEq");
    require(ampCtrl.preamp.voicing == tweaker40::amp::VoicingMode::BRIT,
            "toAmpControls Amp VoicingMode BRIT");
    require(ampCtrl.powerAmp.mode == tweaker40::amp::PowerMode::Modern,
            "toAmpControls Amp PowerMode Modern");
    require(ampCtrl.powerAmp.impedanceTap == tweaker40::amp::ImpedanceTap::Ohms16,
            "toAmpControls custom PowerAmpControls preserved");
    require(ampCtrl.fxLoop.loopActive && ampCtrl.fxLoop.level == tweaker40::amp::FxLoopLevel::Line,
            "toAmpControls custom FxLoopControls preserved");
    require(std::abs(ampCtrl.inputScaleVolts - 0.5) < 1.0e-12
                && std::abs(ampCtrl.outputScale - 0.25) < 1.0e-12,
            "toAmpControls scales preserved");

    const auto badScales = PreampControlMapper::toAmpControls(
        mapped, fx, pwr, std::numeric_limits<double>::quiet_NaN(), -2.0);
    require(std::abs(badScales.inputScaleVolts - 1.0) < 1.0e-12
                && std::abs(badScales.outputScale - 1.0) < 1.0e-12,
            "toAmpControls sanitizes invalid scales");
}

void testEnabledCircuitEngineModesAndZeroAlloc()
{
    Tweaker40AudioProcessor proc;
    proc.setCircuitEngineEnabled(true);
    require(proc.circuitEngineEnabled(), "circuitEngineEnabled toggles true");

    auto setParamNorm = [&](const char* id, float norm) {
        auto* param = proc.apvts().getParameter(id);
        require(param != nullptr, "param exists in enabled engine test");
        if (param != nullptr)
            param->setValueNotifyingHost(norm);
    };

    auto measureModeRms = [&](float voicingNorm, float cleanHotNorm, float vintageModernNorm) -> double {
        setParamNorm(ParamIDs::gain, 0.5f);
        setParamNorm(ParamIDs::master, 0.6f);
        setParamNorm(ParamIDs::bass, 0.5f);
        setParamNorm(ParamIDs::mid, 0.5f);
        setParamNorm(ParamIDs::treble, 0.5f);
        setParamNorm(ParamIDs::tight, 0.0f);
        setParamNorm(ParamIDs::bright, 0.0f);
        setParamNorm(ParamIDs::deep, 0.0f);
        setParamNorm(ParamIDs::voicing, voicingNorm);
        setParamNorm(ParamIDs::cleanHot, cleanHotNorm);
        setParamNorm(ParamIDs::vintageModern, vintageModernNorm);

        proc.releaseResources();
        proc.setPlayConfigDetails(2, 2, 48000.0, 256);
        proc.prepareToPlay(48000.0, 256);
        require(proc.ampEngine().isPrepared(), "ampEngine prepared after prepareToPlay");

        constexpr int kBlockSize = 256;
        constexpr int kNumBlocks = 3; // 768 samples total
        constexpr double kFs = 48000.0;
        constexpr double kFreqHz = 1000.0;
        juce::AudioBuffer<float> buffer(2, kBlockSize);
        juce::MidiBuffer midi;

        double sumSq = 0.0;
        int sampleIdx = 0;
        for (int b = 0; b < kNumBlocks; ++b)
        {
            for (int i = 0; i < kBlockSize; ++i)
            {
                const float x = static_cast<float>(
                    0.1 * std::sin(2.0 * std::numbers::pi * kFreqHz * (static_cast<double>(++sampleIdx) / kFs)));
                buffer.setSample(0, i, x);
                buffer.setSample(1, i, x);
            }
            proc.processBlock(buffer, midi);
            for (int i = 0; i < kBlockSize; ++i)
            {
                const float y0 = buffer.getSample(0, i);
                const float y1 = buffer.getSample(1, i);
                require(std::isfinite(y0) && std::isfinite(y1), "enabled processBlock finite output");
                require(bitsEqual(y0, y1), "enabled stereo dual-mono output deterministic");
                sumSq += static_cast<double>(y0) * static_cast<double>(y0);
            }
        }
        return std::sqrt(sumSq / static_cast<double>(kBlockSize * kNumBlocks));
    };

    const double usaCleanRms = measureModeRms(0.0f, 0.0f, 0.0f);
    const double acCleanRms = measureModeRms(0.5f, 0.0f, 0.0f);
    const double britCleanRms = measureModeRms(1.0f, 0.0f, 0.0f);
    const double usaHotRms = measureModeRms(0.0f, 1.0f, 0.0f);
    const double usaModernRms = measureModeRms(0.0f, 0.0f, 1.0f);

    std::cout << "Plugin Tweaker40Amp RMS: USA=" << usaCleanRms
              << ", AC=" << acCleanRms
              << ", BRIT=" << britCleanRms
              << ", HOT=" << usaHotRms
              << ", Modern=" << usaModernRms << " V\n";

    require(britCleanRms > usaCleanRms && usaCleanRms > acCleanRms,
            "enabled mode distinct RMS ordering BRIT > USA > AC");
    require(usaHotRms > usaCleanRms, "enabled mode Hot > Clean RMS");
    require(usaModernRms > usaCleanRms * 1.1,
            "enabled mode Modern vs Vintage distinct RMS");

    // Live APVTS update + mallinfo2() 0-alloc check + NaN containment + mono/mono->stereo layouts.
    proc.releaseResources();
    proc.setPlayConfigDetails(2, 2, 48000.0, 64);
    proc.prepareToPlay(48000.0, 64);

    juce::AudioBuffer<float> rtBuf(2, 64);
    juce::MidiBuffer midi;
    rtBuf.clear();
    proc.processBlock(rtBuf, midi);

    setParamNorm(ParamIDs::voicing, 1.0f);       // BRIT
    setParamNorm(ParamIDs::cleanHot, 1.0f);      // Hot
    setParamNorm(ParamIDs::vintageModern, 1.0f); // Modern
    setParamNorm(ParamIDs::gain, 0.85f);

#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    for (int block = 0; block < 8; ++block)
    {
        for (int i = 0; i < 64; ++i)
        {
            const float x = static_cast<float>(
                0.1 * std::sin(2.0 * std::numbers::pi * 1000.0 * (static_cast<double>(block * 64 + i + 1) / 48000.0)));
            rtBuf.setSample(0, i, x);
            rtBuf.setSample(1, i, x);
        }
        if (block == 3)
        {
            rtBuf.setSample(0, 5, std::numeric_limits<float>::quiet_NaN());
            rtBuf.setSample(1, 6, std::numeric_limits<float>::infinity());
            rtBuf.setSample(0, 7, -std::numeric_limits<float>::infinity());
        }
        proc.processBlock(rtBuf, midi);
        for (int i = 0; i < 64; ++i)
        {
            require(std::isfinite(rtBuf.getSample(0, i)) && std::isfinite(rtBuf.getSample(1, i)),
                    "enabled processBlock NaN/Inf containment");
        }
    }
#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    require(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd,
            "enabled processBlock performs zero heap allocations");
#endif
    require(proc.ampEngine().lastNonFiniteCount() == 0,
            "processBlock sanitizes NaN/Inf before ampEngine");

    // Mono->Mono and Mono->Stereo in enabled mode
    proc.releaseResources();
    proc.setPlayConfigDetails(1, 1, 48000.0, 64);
    proc.prepareToPlay(48000.0, 64);
    juce::AudioBuffer<float> monoBuf(1, 64);
    for (int i = 0; i < 64; ++i)
        monoBuf.setSample(0, i, 0.1f * std::sin(0.1f * static_cast<float>(i + 1)));
    proc.processBlock(monoBuf, midi);
    double monoPeak = 0.0;
    for (int i = 0; i < 64; ++i)
    {
        const float y = monoBuf.getSample(0, i);
        require(std::isfinite(y), "enabled mono->mono finite");
        monoPeak = std::max(monoPeak, std::abs(static_cast<double>(y)));
    }
    require(monoPeak > 0.01, "enabled mono->mono non-zero output");

    proc.releaseResources();
    proc.setPlayConfigDetails(1, 2, 48000.0, 64);
    proc.prepareToPlay(48000.0, 64);
    juce::AudioBuffer<float> monoStereoBuf(2, 64);
    monoStereoBuf.clear();
    for (int i = 0; i < 64; ++i)
        monoStereoBuf.setSample(0, i, 0.1f * std::sin(0.1f * static_cast<float>(i + 1)));
    proc.processBlock(monoStereoBuf, midi);
    for (int i = 0; i < 64; ++i)
    {
        require(std::isfinite(monoStereoBuf.getSample(0, i))
                    && bitsEqual(monoStereoBuf.getSample(0, i), monoStereoBuf.getSample(1, i)),
                "enabled mono->stereo finite & dual-mono");
    }

    proc.releaseResources();
}

void testGate6HostTortureAndSafety()
{
    Tweaker40AudioProcessor proc;

    auto setParamNorm = [&](const char* id, float norm) {
        auto* param = proc.apvts().getParameter(id);
        require(param != nullptr, "param exists in Gate 6 torture test");
        if (param != nullptr)
            param->setValueNotifyingHost(norm);
    };

    // Calibration sanitization + nominal calibrated circuit engine verification.
    proc.setEngineCalibration(std::numeric_limits<double>::quiet_NaN(), -0.5);
    proc.setPlayConfigDetails(2, 2, 48000.0, 128);
    proc.prepareToPlay(48000.0, 128);
    require(std::abs(proc.ampEngine().controls().inputScaleVolts - 1.0) < 1.0e-12
                && std::abs(proc.ampEngine().controls().outputScale - 1.0) < 1.0e-12,
            "setEngineCalibration sanitizes non-finite / non-positive inputs to 1.0");
    proc.releaseResources();

    proc.enableCalibratedCircuitEngine();
    require(proc.circuitEngineEnabled(), "enableCalibratedCircuitEngine enables circuit engine");

    // 1) Calibrated HOT mode headroom test (<= 1.2 V peak on nominal 0.5-1.0 guitar input).
    setParamNorm(ParamIDs::gain, 1.0f);
    setParamNorm(ParamIDs::master, 1.0f);
    setParamNorm(ParamIDs::bass, 0.5f);
    setParamNorm(ParamIDs::mid, 0.5f);
    setParamNorm(ParamIDs::treble, 0.75f);
    setParamNorm(ParamIDs::tight, 0.0f);
    setParamNorm(ParamIDs::bright, 1.0f);
    setParamNorm(ParamIDs::deep, 1.0f);
    setParamNorm(ParamIDs::voicing, 1.0f);       // BRIT
    setParamNorm(ParamIDs::cleanHot, 1.0f);      // Hot
    setParamNorm(ParamIDs::vintageModern, 1.0f); // Modern

    proc.setPlayConfigDetails(2, 2, 48000.0, 256);
    // Allow JUCE TimerThread / InternalMessageQueue's one-time 100ms startup allocation to settle
    // before measuring processBlock() with process-wide mallinfo2().
    std::this_thread::sleep_for(std::chrono::milliseconds(130));
    proc.prepareToPlay(48000.0, 256);
    require(std::abs(proc.ampEngine().controls().inputScaleVolts - 0.15) < 1.0e-12
                && std::abs(proc.ampEngine().controls().outputScale - 0.035) < 1.0e-12,
            "calibrated engine applies 0.15 V / 0.035 nominal scales");

    {
        juce::AudioBuffer<float> headroomBuf(2, 256);
        juce::MidiBuffer midi;
        double peakHot = 0.0;
        for (int b = 0; b < 8; ++b)
        {
            for (int i = 0; i < 256; ++i)
            {
                const double t = static_cast<double>(b * 256 + i) / 48000.0;
                const float x = static_cast<float>(0.95 * std::sin(2.0 * std::numbers::pi * 220.0 * t));
                headroomBuf.setSample(0, i, x);
                headroomBuf.setSample(1, i, x);
            }
            proc.processBlock(headroomBuf, midi);
            for (int i = 0; i < 256; ++i)
            {
                const float y0 = headroomBuf.getSample(0, i);
                const float y1 = headroomBuf.getSample(1, i);
                require(std::isfinite(y0) && std::isfinite(y1), "calibrated HOT output finite");
                require(std::fpclassify(y0) != FP_SUBNORMAL && std::fpclassify(y1) != FP_SUBNORMAL,
                        "calibrated HOT output free of subnormals");
                peakHot = std::max(peakHot, std::abs(static_cast<double>(y0)));
            }
        }
        std::cout << "Gate 6 calibrated HOT peak (0.95 V guitar in): " << peakHot << " V\n";
        require(peakHot > 0.05 && peakHot <= 1.2,
                "calibrated HOT mode keeps DAW headroom in (0.05, 1.2] V");
        require(proc.safetyMonitor().nonFiniteCount() == 0,
                "calibrated HOT safetyMonitor zero non-finite detections");
    }

    // 2) Variable block sizes (1, 7, 31, 64, 128, 256, 512, 1024).
    {
        const std::array<int, 8> blockSizes{1, 7, 31, 64, 128, 256, 512, 1024};
        juce::MidiBuffer midi;
        int sampleCursor = 0;
        for (int bs : blockSizes)
        {
            juce::AudioBuffer<float> varBuf(2, bs);
            for (int i = 0; i < bs; ++i)
            {
                const double t = static_cast<double>(sampleCursor++) / 48000.0;
                const float x = static_cast<float>(0.5 * std::sin(2.0 * std::numbers::pi * 330.0 * t));
                varBuf.setSample(0, i, x);
                varBuf.setSample(1, i, x);
            }
            proc.processBlock(varBuf, midi);
            require(proc.safetyMonitor().lastMetrics().numSamples == static_cast<std::size_t>(bs),
                    "safetyMonitor tracks variable block size");
            for (int i = 0; i < bs; ++i)
            {
                const float y0 = varBuf.getSample(0, i);
                const float y1 = varBuf.getSample(1, i);
                require(std::isfinite(y0) && std::isfinite(y1), "variable block output finite");
                require(std::fpclassify(y0) != FP_SUBNORMAL && std::fpclassify(y1) != FP_SUBNORMAL,
                        "variable block output zero subnormals");
            }
        }
    }

    // 3) Rapid sample-rate cycling (44100, 48000, 88200, 96000 Hz).
    {
        const std::array<double, 4> sampleRates{44100.0, 48000.0, 88200.0, 96000.0};
        juce::AudioBuffer<float> srBuf(2, 128);
        juce::MidiBuffer midi;
        for (double sr : sampleRates)
        {
            proc.releaseResources();
            proc.setPlayConfigDetails(2, 2, sr, 128);
            proc.prepareToPlay(sr, 128);
            require(proc.ampEngine().isPrepared(), "ampEngine prepared across sample-rate cycling");
            require(proc.safetyMonitor().overrunCount() == 0,
                    "safetyMonitor resets cleanly on sample-rate cycling");

            for (int b = 0; b < 2; ++b)
            {
                for (int i = 0; i < 128; ++i)
                {
                    const double t = static_cast<double>(b * 128 + i) / sr;
                    const float x = static_cast<float>(0.6 * std::sin(2.0 * std::numbers::pi * 440.0 * t));
                    srBuf.setSample(0, i, x);
                    srBuf.setSample(1, i, x);
                }
                proc.processBlock(srBuf, midi);
                for (int i = 0; i < 128; ++i)
                {
                    require(std::isfinite(srBuf.getSample(0, i)) && std::isfinite(srBuf.getSample(1, i)),
                            "sample-rate cycling finite output");
                }
            }
        }
    }

    // 4) Simultaneous 12-parameter automation + mallinfo2() 0 allocs + denormal/NaN/Inf injection.
    {
        proc.releaseResources();
        proc.setPlayConfigDetails(2, 2, 48000.0, 128);
        proc.prepareToPlay(48000.0, 128);

        juce::AudioBuffer<float> tortBuf(2, 128);
        juce::MidiBuffer midi;
        tortBuf.clear();
        proc.processBlock(tortBuf, midi);

        for (int step = 0; step < 12; ++step)
        {
            const float f = static_cast<float>(step) / 11.0f;
            setParamNorm(ParamIDs::gain, 0.2f + 0.8f * f);
            setParamNorm(ParamIDs::master, 0.9f - 0.6f * f);
            setParamNorm(ParamIDs::bass, f);
            setParamNorm(ParamIDs::mid, 1.0f - f);
            setParamNorm(ParamIDs::treble, 0.1f + 0.85f * f);
            setParamNorm(ParamIDs::tight, (step % 2 == 0) ? 1.0f : 0.0f);
            setParamNorm(ParamIDs::bright, (step % 3 == 0) ? 1.0f : 0.0f);
            setParamNorm(ParamIDs::deep, (step % 4 == 0) ? 1.0f : 0.0f);
            setParamNorm(ParamIDs::vintageModern, (step % 2 == 1) ? 1.0f : 0.0f);
            setParamNorm(ParamIDs::midCut, (step % 3 == 2) ? 1.0f : 0.0f);
            setParamNorm(ParamIDs::voicing, static_cast<float>(step % 3) * 0.5f);
            setParamNorm(ParamIDs::cleanHot, (step % 2 == 0) ? 1.0f : 0.0f);

            for (int i = 0; i < 128; ++i)
            {
                const double t = static_cast<double>(step * 128 + i) / 48000.0;
                const float x = static_cast<float>(0.55 * std::sin(2.0 * std::numbers::pi * 196.0 * t));
                tortBuf.setSample(0, i, x);
                tortBuf.setSample(1, i, x);
            }
            if (step == 5)
            {
                tortBuf.setSample(0, 0, std::numeric_limits<float>::denorm_min());
                tortBuf.setSample(1, 0, -std::numeric_limits<float>::denorm_min());
                tortBuf.setSample(0, 1, 1.0e-40f);
                tortBuf.setSample(0, 2, std::numeric_limits<float>::quiet_NaN());
                tortBuf.setSample(1, 3, std::numeric_limits<float>::signaling_NaN());
                tortBuf.setSample(0, 4, std::numeric_limits<float>::infinity());
                tortBuf.setSample(1, 5, -std::numeric_limits<float>::infinity());
            }

#if TWEAKER40_HAS_MALLINFO2
            const auto before = mallinfo2();
#endif
            proc.processBlock(tortBuf, midi);
#if TWEAKER40_HAS_MALLINFO2
            const auto after = mallinfo2();
            require(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd,
                    "Gate 6 automated processBlock performs zero heap allocations");
#endif
            for (int i = 0; i < 128; ++i)
            {
                const float y0 = tortBuf.getSample(0, i);
                const float y1 = tortBuf.getSample(1, i);
                require(std::isfinite(y0) && std::isfinite(y1),
                        "Gate 6 torture output finite");
                require(std::fpclassify(y0) != FP_SUBNORMAL && std::fpclassify(y1) != FP_SUBNORMAL,
                        "Gate 6 torture output zero subnormals");
            }
        }

        require(proc.safetyMonitor().nonFiniteCount() == 0,
                "Gate 6 safetyMonitor nonFiniteCount == 0");
        require(proc.ampEngine().lastNonFiniteCount() == 0,
                "Gate 6 ampEngine lastNonFiniteCount == 0");
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
        require(proc.safetyMonitor().lastMetrics().flushToZeroActive,
                "Gate 6 processBlock ScopedNoDenormals FTZ active");
#endif
    }

    // 5) Tweaker40Editor construct / timer refresh / paint / destroy lifecycle test.
    {
        std::unique_ptr<juce::AudioProcessorEditor> baseEditor(proc.createEditor());
        auto* editor = dynamic_cast<tweaker40::ui::Tweaker40Editor*>(baseEditor.get());
        require(editor != nullptr, "createEditor returns Tweaker40Editor");
        if (editor != nullptr)
        {
            require(editor->getWidth() > 0 && editor->getHeight() > 0,
                    "Tweaker40Editor has non-zero bounds");
            editor->setSize(640, 460);
            editor->resized();
            std::jthread audio([&] {
                juce::AudioBuffer<float> buffer(2, 128);
                juce::MidiBuffer midi;
                for (int i = 0; i < 16; ++i)
                {
                    buffer.clear();
                    proc.processBlock(buffer, midi);
                }
            });
            for (int i = 0; i < 16; ++i)
                editor->refreshStatusNow();
            audio.join();
            const auto telemetry = proc.editorTelemetry();
            require(std::isfinite(telemetry.bPlusOtCtVolts) && telemetry.bPlusOtCtVolts > 0.0
                        && telemetry.cpuLoadPercent > 0.0,
                    "editor sees finite circuit telemetry after processing");
            const auto& status = editor->statusText();
            require(status.contains("Engine: Circuit"), "Tweaker40Editor status shows Engine: Circuit");
            require(status.contains("B+ OT CT:"), "Tweaker40Editor status shows B+ OT CT sag voltage");
            require(status.contains("CPU:"), "Tweaker40Editor status shows CPU load");
            require(status.contains("Overruns:"), "Tweaker40Editor status shows Overruns");

            juce::Image canvas(juce::Image::ARGB, editor->getWidth(), editor->getHeight(), true);
            juce::Graphics g(canvas);
            editor->paintEntireComponent(g, true);
        }
        baseEditor.reset();
    }

    proc.releaseResources();
}

} // namespace

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    testDspStub();
    testParameterLayout();
    testProcessorPassthroughAndSanitization();
    testStateRoundTrip();
    testFactoryProcessesCircuitAudio();
    testPreampControlMapperTruthTablesAndSmoothing();
    testProcessBlockParameterUpdateAndZeroAlloc();
    testToAmpControlsMapping();
    testEnabledCircuitEngineModesAndZeroAlloc();
    testGate6HostTortureAndSafety();

    if (gFailed)
        return 1;

    std::cout << "All plugin passthrough tests passed.\n";
    return 0;
}
