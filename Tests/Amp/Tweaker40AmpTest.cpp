#include "Amp/Tweaker40Amp.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define TWEAKER40_HAS_MALLINFO2 1
#else
#define TWEAKER40_HAS_MALLINFO2 0
#endif

namespace {

using tweaker40::amp::FxLoopLevel;
using tweaker40::amp::PowerMode;
using tweaker40::amp::Tweaker40Amp;
using tweaker40::amp::Tweaker40AmpControls;
using tweaker40::amp::VoicingMode;
using tweaker40::circuit::SolveStatus;

struct ChainStats {
    double rms = 0.0;
    double peak = 0.0;
    double endBPlusOtCt = 0.0;
    double minBPlusOtCt = 1e9;
    double endBPlusPi = 0.0;
};

ChainStats runShortTone(Tweaker40Amp& amp,
                        const Tweaker40AmpControls& c,
                        double inputPeak,
                        double freqHz,
                        std::size_t numSamples = 1200)
{
    assert(amp.setControls(c));
    assert(amp.resetToDc() == SolveStatus::Ok);

    constexpr double kFs = 48000.0;
    const double dt = 1.0 / kFs;
    const double omega = 2.0 * std::numbers::pi * freqHz;

    ChainStats stats{};
    double sumSq = 0.0;
    for (std::size_t i = 1; i <= numSamples; ++i) {
        const double x = inputPeak * std::sin(omega * (static_cast<double>(i) * dt));
        double y = 0.0;
        const auto st = amp.processSample(x, y);
        assert(st == SolveStatus::Ok);
        assert(amp.lastConverged());
        assert(std::isfinite(y));
        sumSq += y * y;
        stats.peak = std::max(stats.peak, std::abs(y));
        stats.minBPlusOtCt = std::min(stats.minBPlusOtCt, amp.powerAmp().bPlusOtCtVolts());
    }
    stats.rms = std::sqrt(sumSq / static_cast<double>(numSamples));
    stats.endBPlusOtCt = amp.powerAmp().bPlusOtCtVolts();
    stats.endBPlusPi = amp.powerAmp().bPlusPiVolts();
    assert(amp.preamp().isWoodburyActive());
    assert(amp.fxLoop().isWoodburyActive());
    assert(amp.powerAmp().isWoodburyActive());
    return stats;
}

void testVoicingsModesAndSag()
{
    Tweaker40Amp amp;
    assert(amp.prepare(48000.0) == SolveStatus::Ok);
    assert(amp.isPrepared());
    assert(amp.lastConverged());
    assert(amp.lastNonFiniteCount() == 0);

    const double idleBPlusOtCt = amp.powerAmp().bPlusOtCtVolts();
    const double idleBPlusPi = amp.powerAmp().bPlusPiVolts();
    assert(std::abs(amp.fxLoop().controls().bPlusPiVolts - idleBPlusPi) < 1e-9);

    auto makeCfg = [](VoicingMode voicing, bool hot, PowerMode pwr, bool fxActive,
                      FxLoopLevel lvl = FxLoopLevel::Instrument, double gain = 0.5) {
        Tweaker40AmpControls c{};
        c.preamp.voicing = voicing;
        c.preamp.hot = hot;
        c.preamp.gain = gain;
        c.preamp.master = 0.6;
        c.fxLoop.loopActive = fxActive;
        c.fxLoop.level = lvl;
        c.powerAmp.mode = pwr;
        return c;
    };

    const auto usaClean = runShortTone(amp, makeCfg(VoicingMode::USA, false, PowerMode::Vintage, false), 0.1, 1000.0);
    const auto acClean = runShortTone(amp, makeCfg(VoicingMode::AC, false, PowerMode::Vintage, false), 0.1, 1000.0);
    const auto britClean = runShortTone(amp, makeCfg(VoicingMode::BRIT, false, PowerMode::Vintage, false), 0.1, 1000.0);
    const auto usaHot = runShortTone(amp, makeCfg(VoicingMode::USA, true, PowerMode::Vintage, false, FxLoopLevel::Instrument, 0.8), 0.15, 1000.0);
    const auto usaModern = runShortTone(amp, makeCfg(VoicingMode::USA, false, PowerMode::Modern, false), 0.1, 1000.0);
    const auto usaFxInst = runShortTone(amp, makeCfg(VoicingMode::USA, false, PowerMode::Vintage, true, FxLoopLevel::Instrument), 0.1, 1000.0);
    const auto usaFxLine = runShortTone(amp, makeCfg(VoicingMode::USA, false, PowerMode::Vintage, true, FxLoopLevel::Line), 0.1, 1000.0);

    std::cout << "Full-chain RMS: USA=" << usaClean.rms
              << ", AC=" << acClean.rms
              << ", BRIT=" << britClean.rms
              << ", HOT=" << usaHot.rms
              << ", Modern=" << usaModern.rms
              << ", FX_INST=" << usaFxInst.rms
              << ", FX_LINE=" << usaFxLine.rms << " V\n";

    assert(britClean.rms > usaClean.rms && usaClean.rms > acClean.rms);
    assert(usaHot.rms > usaClean.rms);
    assert(std::abs(usaModern.rms - usaClean.rms) > 0.05);
    assert(usaFxLine.rms > usaFxInst.rms);
    assert(usaFxInst.rms < usaClean.rms);

    // Heavy overdrive sag droop on B_PLUS_OT_CT and B+ coupling into FxLoopStage
    auto sagCfg = makeCfg(VoicingMode::BRIT, true, PowerMode::Modern, true, FxLoopLevel::Line, 0.95);
    sagCfg.preamp.master = 0.95;
    const auto sagStats = runShortTone(amp, sagCfg, 0.5, 150.0, 1440);
    const double sagDroop = idleBPlusOtCt - sagStats.minBPlusOtCt;
    std::cout << "Overdrive B_PLUS_OT_CT idle=" << idleBPlusOtCt
              << " V, min=" << sagStats.minBPlusOtCt
              << " V (droop=" << sagDroop << " V), endBPlusPi=" << sagStats.endBPlusPi
              << " V, fxLoop B_PLUS_PI=" << amp.fxLoop().controls().bPlusPiVolts << " V\n";
    assert(sagDroop > 0.2);
    assert(amp.fxLoop().controls().bPlusPiVolts < idleBPlusPi - 0.1);
    assert(std::abs(amp.fxLoop().controls().bPlusPiVolts - sagStats.endBPlusPi) < 0.05);

    // resetToDc() returns to idle operating point
    assert(amp.resetToDc() == SolveStatus::Ok);
    assert(std::abs(amp.powerAmp().bPlusOtCtVolts() - idleBPlusOtCt) < 1e-3);
    assert(std::abs(amp.powerAmp().bPlusPiVolts() - idleBPlusPi) < 1e-3);
}

void testZeroAllocAndSafety()
{
    static_assert(noexcept(std::declval<Tweaker40Amp&>().solveDcOperatingPoint()));
    static_assert(noexcept(std::declval<Tweaker40Amp&>().resetToDc()));
    static_assert(noexcept(std::declval<Tweaker40Amp&>().setControls(std::declval<const Tweaker40AmpControls&>())));
    static_assert(noexcept(std::declval<Tweaker40Amp&>().processSample(0.0, std::declval<double&>())));
    static_assert(noexcept(std::declval<Tweaker40Amp&>().processBlock(
        std::declval<std::span<const double>>(), std::declval<std::span<double>>())));

    Tweaker40Amp uninit;
    double out = 42.0;
    assert(!uninit.isPrepared());
    assert(uninit.solveDcOperatingPoint() == SolveStatus::InvalidTopology);
    assert(uninit.resetToDc() == SolveStatus::InvalidTopology);
    assert(!uninit.setControls(Tweaker40AmpControls{}));
    assert(uninit.processSample(0.0, out) == SolveStatus::InvalidTopology);
    assert(std::abs(out) <= 0.0);

    Tweaker40Amp amp;
    assert(amp.prepare(48000.0) == SolveStatus::Ok);

    std::array<double, 512> inBuf{};
    std::array<double, 512> outBuf{};
    const double dt = 1.0 / 48000.0;
    const double omega = 2.0 * std::numbers::pi * 1000.0;
    for (std::size_t i = 0; i < inBuf.size(); ++i)
        inBuf[i] = 0.2 * std::sin(omega * (static_cast<double>(i) * dt));

#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    Tweaker40AmpControls c{};
    c.preamp.hot = true;
    c.preamp.voicing = VoicingMode::AC;
    c.fxLoop.loopActive = true;
    c.powerAmp.mode = PowerMode::Modern;
    assert(amp.setControls(c));
    assert(amp.processBlock(inBuf, outBuf) == SolveStatus::Ok);
    assert(amp.resetToDc() == SolveStatus::Ok);
#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
    for (double v : outBuf)
        assert(std::isfinite(v));

    // Invalid controls & NaN/Inf containment
    Tweaker40AmpControls bad = c;
    bad.inputScaleVolts = -1.0;
    assert(!amp.setControls(bad));
    bad = c;
    bad.powerAmp.speakerOhms = 0.0;
    assert(!amp.setControls(bad));
    assert(amp.controls().preamp.voicing == VoicingMode::AC);

    assert(amp.processSample(0.1, out) == SolveStatus::Ok);
    const double safeOut = out;
    assert(amp.processSample(std::numeric_limits<double>::quiet_NaN(), out) == SolveStatus::NonFinite);
    assert(std::abs(out - safeOut) <= 0.0);
    assert(amp.lastNonFiniteCount() == 1);
    assert(!amp.lastConverged());
    assert(amp.processSample(std::numeric_limits<double>::infinity(), out) == SolveStatus::NonFinite);
    assert(std::abs(out - safeOut) <= 0.0);
    assert(amp.lastNonFiniteCount() == 2);

    assert(amp.processSample(0.05, out) == SolveStatus::Ok);
    assert(amp.lastConverged());
    assert(std::isfinite(out));
}

void testNominalCalibrationAndControlShortCircuit()
{
    constexpr auto kCalDefault = Tweaker40AmpControls::withNominalPluginCalibration();
    static_assert(!(Tweaker40AmpControls::kNominalGuitarDiInputScaleVolts < 0.15) &&
                  !(0.15 < Tweaker40AmpControls::kNominalGuitarDiInputScaleVolts));
    static_assert(!(Tweaker40AmpControls::kNominalSpeakerHeadroomOutputScale < 0.035) &&
                  !(0.035 < Tweaker40AmpControls::kNominalSpeakerHeadroomOutputScale));
    static_assert(!(kCalDefault.inputScaleVolts < 0.15) && !(0.15 < kCalDefault.inputScaleVolts));
    static_assert(!(kCalDefault.outputScale < 0.035) && !(0.035 < kCalDefault.outputScale));

    Tweaker40AmpControls hotCfg{};
    hotCfg.preamp.voicing = VoicingMode::BRIT;
    hotCfg.preamp.hot = true;
    hotCfg.preamp.gain = 0.95;
    hotCfg.preamp.master = 0.95;
    hotCfg.fxLoop.loopActive = true;
    hotCfg.fxLoop.level = FxLoopLevel::Line;
    hotCfg.powerAmp.mode = PowerMode::Modern;
    hotCfg = Tweaker40AmpControls::withNominalPluginCalibration(hotCfg);

    Tweaker40Amp ampA;
    Tweaker40Amp ampB;
    assert(ampA.prepare(48000.0, hotCfg) == SolveStatus::Ok);
    assert(ampB.prepare(48000.0, hotCfg) == SolveStatus::Ok);
    // Re-preparing with identical non-default controls must still apply them cleanly.
    assert(ampA.prepare(48000.0, hotCfg) == SolveStatus::Ok);

    constexpr std::size_t kBlockSize = 128;
    constexpr std::size_t kNumBlocks = 12;
    std::array<double, kBlockSize> inBlock{};
    std::array<double, kBlockSize> outBlockA{};
    std::array<double, kBlockSize> outBlockB{};
    constexpr double kFs = 48000.0;
    const double dt = 1.0 / kFs;
    const double omega = 2.0 * std::numbers::pi * 220.0;

    double peakCalibrated = 0.0;
    double maxParityErr = 0.0;

#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    for (std::size_t b = 0; b < kNumBlocks; ++b) {
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            const std::size_t sampleIdx = b * kBlockSize + i + 1;
            inBlock[i] = std::sin(omega * (static_cast<double>(sampleIdx) * dt));
        }
        assert(ampA.setControls(hotCfg));
        assert(ampA.processBlock(inBlock, outBlockA) == SolveStatus::Ok);
        assert(ampB.processBlock(inBlock, outBlockB) == SolveStatus::Ok);
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            assert(std::isfinite(outBlockA[i]));
            peakCalibrated = std::max(peakCalibrated, std::abs(outBlockA[i]));
            maxParityErr = std::max(maxParityErr, std::abs(outBlockA[i] - outBlockB[i]));
        }
    }
#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif

    std::cout << "Calibrated HOT overdrive peak=" << peakCalibrated
              << ", repeated setControls parity maxErr=" << maxParityErr << "\n";
    assert(peakCalibrated > 0.05 && peakCalibrated <= 1.5);
    assert(maxParityErr <= 0.0);
    assert(ampA.preamp().isWoodburyActive());
    assert(ampA.fxLoop().isWoodburyActive());
    assert(ampA.powerAmp().isWoodburyActive());

    // Changing a control after repeated identical setControls still updates DSP output.
    Tweaker40AmpControls lowerGainCfg = hotCfg;
    lowerGainCfg.preamp.gain = 0.2;
    lowerGainCfg.preamp.master = 0.25;
    assert(ampA.setControls(lowerGainCfg));
    assert(ampA.processBlock(inBlock, outBlockA) == SolveStatus::Ok);
    assert(ampB.processBlock(inBlock, outBlockB) == SolveStatus::Ok);
    double maxDiffAfterChange = 0.0;
    for (std::size_t i = 0; i < kBlockSize; ++i)
        maxDiffAfterChange = std::max(maxDiffAfterChange, std::abs(outBlockA[i] - outBlockB[i]));
    assert(maxDiffAfterChange > 0.05);
}

} // namespace

int main()
{
    testVoicingsModesAndSag();
    testZeroAllocAndSafety();
    testNominalCalibrationAndControlShortCircuit();
    std::cout << "All Tweaker40Amp tests passed.\n";
    return 0;
}
