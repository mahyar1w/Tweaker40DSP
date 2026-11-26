#include "Plugin/PluginProcessor.h"

#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <thread>

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define TWEAKER40_TEST_MALLINFO 1
#endif

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    using namespace tweaker40::plugin;
    std::unique_ptr<juce::AudioProcessor> a(createPluginFilter());
    std::unique_ptr<juce::AudioProcessor> b(createPluginFilter());
    auto& source = dynamic_cast<Tweaker40AudioProcessor&>(*a);
    auto& restored = dynamic_cast<Tweaker40AudioProcessor&>(*b);
    assert(a->getName() == "Tweaker 40 Math");
    assert(a->getParameters().size() == 12);
    assert(source.apvts().state.getType().toString() == "Tweaker40MathState");
    assert(a->getNumPrograms() == 7);
    assert(a->getProgramName(0) == "Default (Noon)");
    assert(a->getProgramName(1) == "California Clean (AIDA-X)");
    assert(a->getProgramName(6) == "British Lead (AIDA-X)");
    a->setCurrentProgram(6);
    assert(a->getCurrentProgram() == 6);
    assert(std::lround(source.apvts().getRawParameterValue(ParamIDs::voicing)->load()) == 2);
    assert(source.apvts().getRawParameterValue(ParamIDs::cleanHot)->load() > 0.5f);
    a->setCurrentProgram(0);
    assert(a->getCurrentProgram() == 0);
    assert(std::abs(source.apvts().getRawParameterValue(ParamIDs::gain)->load() - 0.5f) < 1e-6f);
    source.apvts().getParameter(ParamIDs::gain)->setValueNotifyingHost(.73f);
    juce::MemoryBlock saved;
    a->getStateInformation(saved);
    b->setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
    assert(std::abs(restored.apvts().getRawParameterValue(ParamIDs::gain)->load() - .73f) < 1e-6f);

    // Verify reworked MathAmp EQ switches and voicings behave physically.
    {
        auto measureRms = [](tweaker40::math::Controls c, double freqHz) {
            tweaker40::math::MathAmp m;
            m.prepare(48000.0, c);
            double sumSq = 0.0;
            constexpr int N = 4800;
            for (int i = 0; i < N; ++i) {
                const double x = 0.02 * std::sin(2.0 * 3.14159265358979323846 * freqHz * i / 48000.0);
                const double y = m.process(x);
                if (i >= N / 2)
                    sumSq += y * y;
            }
            return std::sqrt(sumSq / (N / 2));
        };
        tweaker40::math::Controls base{};
        // Tight attenuates low end (~100 Hz).
        tweaker40::math::Controls tight = base;
        tight.tight = true;
        assert(measureRms(tight, 100.0) < measureRms(base, 100.0) * 0.55);
        // Deep overrides Tight.
        tweaker40::math::Controls deep = tight;
        deep.deep = true;
        assert(std::abs(measureRms(deep, 100.0) - measureRms(base, 100.0)) < 1e-9);
        // Bright boosts highs (~5 kHz), stronger at low gain than high gain.
        tweaker40::math::Controls lowGain = base; lowGain.gain = 0.2;
        tweaker40::math::Controls lowBright = lowGain; lowBright.bright = true;
        tweaker40::math::Controls highGain = base; highGain.gain = 0.8;
        tweaker40::math::Controls highBright = highGain; highBright.bright = true;
        const double lowRatio = measureRms(lowBright, 5000.0) / measureRms(lowGain, 5000.0);
        const double highRatio = measureRms(highBright, 5000.0) / measureRms(highGain, 5000.0);
        assert(lowRatio > 1.5 && lowRatio > highRatio);
        // Schematic AC mid-scoop (~1.5 kHz) and BRIT low-mid boost (~400 Hz) relative to USA.
        tweaker40::math::Controls ac = base; ac.voicing = 1;
        tweaker40::math::Controls brit = base; brit.voicing = 2;
        assert(measureRms(ac, 1500.0) < measureRms(base, 1500.0) * 0.75);
        assert(measureRms(brit, 400.0) > measureRms(base, 400.0) * 1.4);
        // Modern raises mids and treble. PRE2 Mid Cut is an independent notch.
        tweaker40::math::Controls mod = base; mod.modern = true;
        assert(measureRms(mod, 470.0) > measureRms(base, 470.0) * 1.1);
        tweaker40::math::Controls cut = base; cut.midCut = true;
        assert(measureRms(cut, 470.0) < measureRms(base, 470.0) * 0.7);
        assert(measureRms(mod, 2700.0) > measureRms(base, 2700.0) * 1.2);
    }

    juce::MidiBuffer midi;
    juce::AudioBuffer<float> storage(2, 512);
#if TWEAKER40_TEST_MALLINFO
    // Let JUCE's timer thread finish its startup allocation before sampling the process-wide heap.
    std::this_thread::sleep_for(std::chrono::milliseconds(130));
#endif
    for (double rate : {44100., 48000., 88200., 96000.}) {
        source.apvts().getParameter(ParamIDs::bass)->setValueNotifyingHost(.5f);
        source.apvts().getParameter(ParamIDs::mid)->setValueNotifyingHost(.5f);
        source.apvts().getParameter(ParamIDs::treble)->setValueNotifyingHost(.5f);
        a->setPlayConfigDetails(2, 2, rate, 128);
        a->prepareToPlay(rate, 128);
        assert(a->getLatencySamples() == tweaker40::math::MathAmp::latencySamples);
        int offset = 0;
        float last = 0;
        double energy = 0;
        source.apvts().getParameter(ParamIDs::cleanHot)->setValueNotifyingHost(0.f);
        for (int block : {1, 7, 32, 64, 128, 512, 512, 256}) {
            if (offset == 104) {
                source.apvts().getParameter(ParamIDs::cleanHot)->setValueNotifyingHost(1.f);
                source.apvts().getParameter(ParamIDs::bass)->setValueNotifyingHost(1.f);
                source.apvts().getParameter(ParamIDs::mid)->setValueNotifyingHost(0.f);
                source.apvts().getParameter(ParamIDs::treble)->setValueNotifyingHost(1.f);
            } else if (offset == 744) {
                source.apvts().getParameter(ParamIDs::bass)->setValueNotifyingHost(0.f);
                source.apvts().getParameter(ParamIDs::mid)->setValueNotifyingHost(1.f);
                source.apvts().getParameter(ParamIDs::treble)->setValueNotifyingHost(0.f);
            }
            for (int i = 0; i < block; ++i) {
                const float x = i == 1 ? std::numeric_limits<float>::quiet_NaN()
                    : .3f * static_cast<float>(std::sin(220.0 * (offset + i) * 6.283185307179586 / rate));
                storage.setSample(0, i, x);
                storage.setSample(1, i, x);
            }
            juce::AudioBuffer<float> view(storage.getArrayOfWritePointers(), 2, block);
#if TWEAKER40_TEST_MALLINFO
            const auto before = mallinfo2();
#endif
            a->processBlock(view, midi);
#if TWEAKER40_TEST_MALLINFO
            const auto after = mallinfo2();
            assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
            for (int i = 0; i < block; ++i) {
                const float y = view.getSample(0, i);
                assert(std::isfinite(y) && std::bit_cast<unsigned>(y) == std::bit_cast<unsigned>(view.getSample(1, i)));
                assert(std::abs(y - last) < 2);
                last = y;
                energy += y * y;
            }
            offset += block;
        }
        assert(energy > .01);
        assert(source.safetyMonitor().nonFiniteCount() == 0);
        a->releaseResources();
    }

    tweaker40::math::MathAmp x, y;
    x.prepare(48000);
    y.prepare(48000);
    for (int i = 0; i < 256; ++i) {
        const double raw = .2 * std::sin(.053 * i);
        auto controls = tweaker40::math::Controls{};
        controls.hot = i >= 32;
        x.setControls(controls);
        if (i == 32)
            y.setControls(controls);
        assert(std::bit_cast<std::uint64_t>(x.process(raw)) == std::bit_cast<std::uint64_t>(y.process(raw)));
    }

}
