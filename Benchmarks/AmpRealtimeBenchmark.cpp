#include "Amp/FxLoopStage.h"
#include "Amp/PowerAmpStage.h"
#include "Amp/PreampStage.h"
#include "Amp/Tweaker40Amp.h"
#include "Amp/V1AStage.h"
#include "DSP/RealtimeSafetyMonitor.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <vector>

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define TWEAKER40_BENCH_HAS_MALLINFO2 1
#endif

namespace {

using tweaker40::amp::FxLoopControls;
using tweaker40::amp::FxLoopLevel;
using tweaker40::amp::FxLoopStage;
using tweaker40::amp::PowerAmpControls;
using tweaker40::amp::PowerAmpStage;
using tweaker40::amp::PowerMode;
using tweaker40::amp::PreampControls;
using tweaker40::amp::PreampStage;
using tweaker40::amp::Tweaker40Amp;
using tweaker40::amp::Tweaker40AmpControls;
using tweaker40::amp::V1AConfig;
using tweaker40::amp::V1AStage;
using tweaker40::amp::VoicingMode;
using tweaker40::circuit::SolveStatus;
using tweaker40::dsp::RealtimeSafetyMonitor;

auto heapUsage() noexcept
{
#if defined(TWEAKER40_BENCH_HAS_MALLINFO2)
    const auto info = mallinfo2();
    return std::array{info.uordblks, info.hblkhd};
#else
    return std::array<std::size_t, 2>{};
#endif
}

struct BenchSummary {
    const char* stageName = "";
    double sampleRateHz = 0.0;
    std::size_t blockSize = 0;
    std::size_t totalSamples = 0;
    double elapsedMs = 0.0;
    double audioMs = 0.0;
    double rtFactor = 0.0;
    double meanCpuPercent = 0.0;
    double maxCpuPercent = 0.0;
    std::size_t overruns = 0;
    std::size_t allocFailures = 0;
    std::size_t nonFinite = 0;
    bool woodburyActive = false;
    bool converged = false;
};

void testRealtimeSafetyMonitor()
{
    RealtimeSafetyMonitor monitor;
    monitor.prepare(48000.0, 128);
    assert(monitor.maxBlockSize() == 128);
    assert(monitor.overrunCount() == 0);
    assert(monitor.allocationFailureCount() == 0);
    assert(monitor.nonFiniteCount() == 0);
    assert(monitor.maxCpuLoadPercent() <= 0.0);
    assert(monitor.meanCpuLoadPercent() <= 0.0);
    (void)monitor.hasFlushToZeroEnabled();

    // Check block timing without allocator instrumentation.
    volatile double sink = 0.0;
    monitor.beginBlock(128);
    double acc = 0.0;
    for (std::size_t i = 0; i < 128; ++i)
        acc += static_cast<double>(i) * 0.001;
    sink = acc;
    (void)sink;
    monitor.endBlock(0);

    const auto m1 = monitor.lastMetrics();
    assert(m1.numSamples == 128);
    assert(m1.blockBudgetMicros > 2666.0 && m1.blockBudgetMicros < 2667.0);
    assert(m1.blockDurationMicros >= 0.0);
    assert(m1.allocationsDetected == 0);
    assert(m1.nonFiniteDetected == 0);
    assert(monitor.allocationFailureCount() == 0);

    // Synthetic overrun + non-finite check (5000 us > 2666.67 us budget at 48 kHz / 128).
    monitor.recordBlock(128, 5000.0, 0, 2);
    const auto m2 = monitor.lastMetrics();
    assert(m2.overrun);
    assert(m2.cpuLoadPercent > 180.0);
    assert(monitor.overrunCount() == 1);
    assert(monitor.nonFiniteCount() == 2);
    assert(monitor.maxCpuLoadPercent() >= m2.cpuLoadPercent);

    // Synthetic allocation failure check.
    monitor.recordBlock(128, 100.0, 64, 0);
    assert(monitor.lastMetrics().allocationsDetected == 64);
    assert(monitor.allocationFailureCount() == 1);

    monitor.reset();
    assert(monitor.overrunCount() == 0);
    assert(monitor.allocationFailureCount() == 0);
    assert(monitor.nonFiniteCount() == 0);
    assert(monitor.maxCpuLoadPercent() <= 0.0);
    assert(monitor.meanCpuLoadPercent() <= 0.0);
    std::cout << "[PASS] RealtimeSafetyMonitor unit checks (ftz="
              << (monitor.hasFlushToZeroEnabled() ? 1 : 0) << ")\n";
}

void fillGuitarLikeSignal(std::vector<double>& buffer, double sampleRateHz, double peak)
{
    const double dt = 1.0 / sampleRateHz;
    constexpr double f1 = 110.0;
    constexpr double f2 = 220.0;
    constexpr double f3 = 329.63;
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        const double t = static_cast<double>(i) * dt;
        const double raw = 0.55 * std::sin(2.0 * std::numbers::pi * f1 * t) +
                           0.30 * std::sin(2.0 * std::numbers::pi * f2 * t) +
                           0.15 * std::sin(2.0 * std::numbers::pi * f3 * t);
        buffer[i] = peak * raw;
    }
}

void printSummary(const BenchSummary& s)
{
    std::cout << std::fixed << std::setprecision(2)
              << "BENCH stage=" << s.stageName
              << " fs=" << static_cast<int>(s.sampleRateHz)
              << " bs=" << s.blockSize
              << " samples=" << s.totalSamples
              << " audioMs=" << s.audioMs
              << " elapsedMs=" << s.elapsedMs
              << " rtFactor=" << s.rtFactor << "x"
              << " meanCpu=" << s.meanCpuPercent << "%"
              << " maxCpu=" << s.maxCpuPercent << "%"
              << " overruns=" << s.overruns
              << " allocs=" << s.allocFailures
              << " nonFinite=" << s.nonFinite
              << " woodbury=" << (s.woodburyActive ? 1 : 0)
              << " converged=" << (s.converged ? 1 : 0)
              << '\n';
}

template <typename ProcessBlockFn>
BenchSummary runMonitoredBlocks(const char* stageName,
                                double sampleRateHz,
                                std::size_t blockSize,
                                const std::vector<double>& input,
                                std::vector<double>& output,
                                ProcessBlockFn&& processBlockFn,
                                bool woodburyActive,
                                bool converged)
{
    RealtimeSafetyMonitor monitor;
    monitor.prepare(sampleRateHz, blockSize);

    const std::size_t numBlocks = input.size() / blockSize;
    const std::size_t totalSamples = numBlocks * blockSize;

    double totalMs = 0.0;
    std::size_t totalNonFinite = 0;
    std::size_t allocationChanges = 0;

    for (std::size_t b = 0; b < numBlocks; ++b) {
        const double* inPtr = input.data() + b * blockSize;
        double* outPtr = output.data() + b * blockSize;
        const auto heapBefore = heapUsage();
        monitor.beginBlock(blockSize);
        const bool blockOk = processBlockFn(inPtr, outPtr, blockSize);
        std::size_t blockNonFinite = blockOk ? 0 : 1;
        for (std::size_t i = 0; i < blockSize; ++i) {
            if (!std::isfinite(outPtr[i]))
                ++blockNonFinite;
        }
        monitor.endBlock(blockNonFinite);
        allocationChanges += heapUsage() != heapBefore;
        totalMs += monitor.lastMetrics().blockDurationMicros * 1e-3;
        totalNonFinite += blockNonFinite;
    }

    const double audioMs = (static_cast<double>(totalSamples) / sampleRateHz) * 1000.0;
    const double rtFactor = (totalMs > 0.0) ? (audioMs / totalMs) : 0.0;

    return BenchSummary{
        stageName,
        sampleRateHz,
        blockSize,
        totalSamples,
        totalMs,
        audioMs,
        rtFactor,
        monitor.meanCpuLoadPercent(),
        monitor.maxCpuLoadPercent(),
        monitor.overrunCount(),
        allocationChanges,
        totalNonFinite,
        woodburyActive,
        converged,
    };
}

void benchmarkSingleStagesAndFullAmp()
{
    constexpr std::array<double, 3> kSampleRates{44100.0, 48000.0, 96000.0};
    constexpr std::array<std::size_t, 5> kBlockSizes{32, 64, 128, 256, 512};
    constexpr double kWindowSeconds = 0.05; // 50 ms per (stage, fs, bs) cell -> crisp CTest runtime

    std::vector<double> input;
    std::vector<double> output;

    for (double fs : kSampleRates) {
        const std::size_t targetSamples = static_cast<std::size_t>(std::round(fs * kWindowSeconds));

        for (std::size_t bs : kBlockSizes) {
            const std::size_t numBlocks = std::max<std::size_t>(1, targetSamples / bs);
            const std::size_t totalSamples = numBlocks * bs;
            input.resize(totalSamples);
            output.resize(totalSamples);

            // 1. V1AStage
            {
                fillGuitarLikeSignal(input, fs, 0.25);
                V1AStage v1a;
                V1AConfig cfg{};
                cfg.hot = true;
                cfg.includeCh1PassiveNetwork = true;
                cfg.gainWiper = 0.75;
                assert(v1a.prepare(fs, cfg) == SolveStatus::Ok);
                // Warm up one sample so steady transient path is settled.
                double warm = 0.0;
                assert(v1a.processSample(0.0, warm) == SolveStatus::Ok);
                const auto s = runMonitoredBlocks(
                    "V1AStage",
                    fs,
                    bs,
                    input,
                    output,
                    [&](const double* inPtr, double* outPtr, std::size_t n) {
                        bool ok = true;
                        for (std::size_t i = 0; i < n; ++i) {
                            if (v1a.processSample(inPtr[i], outPtr[i]) != SolveStatus::Ok)
                                ok = false;
                        }
                        return ok;
                    },
                    true,
                    v1a.lastStatus() == SolveStatus::Ok);
                printSummary(s);
                assert(s.allocFailures == 0);
                assert(s.nonFinite == 0);
                assert(s.converged);
            }

            // 2. PreampStage
            {
                fillGuitarLikeSignal(input, fs, 0.25);
                PreampStage preamp;
                PreampControls cfg{};
                cfg.voicing = VoicingMode::BRIT;
                cfg.hot = true;
                cfg.gain = 0.75;
                cfg.master = 0.65;
                assert(preamp.prepare(fs, cfg) == SolveStatus::Ok);
                double warm = 0.0;
                assert(preamp.processSample(0.0, warm) == SolveStatus::Ok);
                const auto s = runMonitoredBlocks(
                    "PreampStage",
                    fs,
                    bs,
                    input,
                    output,
                    [&](const double* inPtr, double* outPtr, std::size_t n) {
                        bool ok = true;
                        for (std::size_t i = 0; i < n; ++i) {
                            if (preamp.processSample(inPtr[i], outPtr[i]) != SolveStatus::Ok)
                                ok = false;
                        }
                        return ok;
                    },
                    preamp.isWoodburyActive(),
                    preamp.lastStatus() == SolveStatus::Ok);
                printSummary(s);
                assert(s.allocFailures == 0);
                assert(s.nonFinite == 0);
                assert(s.converged);
                assert(s.woodburyActive);
            }

            // 3. FxLoopStage
            {
                fillGuitarLikeSignal(input, fs, 1.0);
                FxLoopStage fx;
                FxLoopControls cfg{};
                cfg.loopActive = true;
                cfg.level = FxLoopLevel::Line;
                assert(fx.prepare(fs, cfg) == SolveStatus::Ok);
                double warm = 0.0;
                assert(fx.processSample(0.0, warm) == SolveStatus::Ok);
                const auto s = runMonitoredBlocks(
                    "FxLoopStage",
                    fs,
                    bs,
                    input,
                    output,
                    [&](const double* inPtr, double* outPtr, std::size_t n) {
                        return fx.processBlock(inPtr, outPtr, n) == SolveStatus::Ok;
                    },
                    fx.isWoodburyActive(),
                    fx.lastConverged());
                printSummary(s);
                assert(s.allocFailures == 0);
                assert(s.nonFinite == 0);
                assert(s.converged);
                assert(s.woodburyActive);
            }

            // 4. PowerAmpStage
            {
                fillGuitarLikeSignal(input, fs, 2.5);
                PowerAmpStage pwr;
                PowerAmpControls cfg{};
                cfg.mode = PowerMode::Modern;
                assert(pwr.prepare(fs, cfg) == SolveStatus::Ok);
                double warm = 0.0;
                assert(pwr.processSample(0.0, warm) == SolveStatus::Ok);
                const auto s = runMonitoredBlocks(
                    "PowerAmpStage",
                    fs,
                    bs,
                    input,
                    output,
                    [&](const double* inPtr, double* outPtr, std::size_t n) {
                        return pwr.processBlock(inPtr, outPtr, n) == SolveStatus::Ok;
                    },
                    pwr.isWoodburyActive(),
                    pwr.lastConverged());
                printSummary(s);
                assert(s.allocFailures == 0);
                assert(s.nonFinite == 0);
                assert(s.converged);
                assert(s.woodburyActive);
            }

            // 5. Tweaker40Amp (Overdrive calibrated nominal guitar DI)
            {
                fillGuitarLikeSignal(input, fs, 0.8);
                Tweaker40Amp amp;
                auto cfg = Tweaker40AmpControls::withNominalPluginCalibration();
                cfg.preamp.voicing = VoicingMode::BRIT;
                cfg.preamp.hot = true;
                cfg.preamp.gain = 0.75;
                cfg.preamp.master = 0.65;
                cfg.fxLoop.loopActive = true;
                cfg.fxLoop.level = FxLoopLevel::Instrument;
                cfg.powerAmp.mode = PowerMode::Modern;
                assert(amp.prepare(fs, cfg) == SolveStatus::Ok);
                for (std::size_t w = 0; w < 64; ++w) {
                    double warm = 0.0;
                    assert(amp.processSample(input[w % input.size()], warm) == SolveStatus::Ok);
                }
                const auto s = runMonitoredBlocks(
                    "Tweaker40Amp_OD",
                    fs,
                    bs,
                    input,
                    output,
                    [&](const double* inPtr, double* outPtr, std::size_t n) {
                        return amp.processBlock(inPtr, outPtr, n) == SolveStatus::Ok;
                    },
                    amp.preamp().isWoodburyActive() &&
                        amp.fxLoop().isWoodburyActive() &&
                        amp.powerAmp().isWoodburyActive(),
                    amp.lastConverged());
                printSummary(s);
                assert(s.allocFailures == 0);
                assert(s.nonFinite == 0);
                assert(s.converged);
                assert(s.woodburyActive);
            }
        }
    }

    // Explicit 48 kHz Clean vs Overdrive Tweaker40Amp RT check (0.25 s, bs=128)
    for (bool hot : {false, true}) {
        constexpr double kFs = 48000.0;
        constexpr std::size_t kBs = 128;
        constexpr std::size_t kSamples = 12032; // 94 blocks (~0.25 s)
        input.resize(kSamples);
        output.resize(kSamples);
        fillGuitarLikeSignal(input, kFs, hot ? 0.8 : 0.4);

        Tweaker40Amp amp;
        auto cfg = Tweaker40AmpControls::withNominalPluginCalibration();
        cfg.preamp.voicing = hot ? VoicingMode::BRIT : VoicingMode::USA;
        cfg.preamp.hot = hot;
        cfg.preamp.gain = hot ? 0.8 : 0.35;
        cfg.preamp.master = 0.65;
        cfg.fxLoop.loopActive = hot;
        cfg.powerAmp.mode = hot ? PowerMode::Modern : PowerMode::Vintage;
        assert(amp.prepare(kFs, cfg) == SolveStatus::Ok);
        for (std::size_t w = 0; w < 64; ++w) {
            double warm = 0.0;
            assert(amp.processSample(input[w % input.size()], warm) == SolveStatus::Ok);
        }

        const auto s = runMonitoredBlocks(
            hot ? "Tweaker40Amp_48k_OD" : "Tweaker40Amp_48k_Clean",
            kFs,
            kBs,
            input,
            output,
            [&](const double* inPtr, double* outPtr, std::size_t n) {
                return amp.processBlock(inPtr, outPtr, n) == SolveStatus::Ok;
            },
            amp.preamp().isWoodburyActive() &&
                amp.fxLoop().isWoodburyActive() &&
                amp.powerAmp().isWoodburyActive(),
            amp.lastConverged());
        printSummary(s);
        assert(s.allocFailures == 0);
        assert(s.nonFinite == 0);
        assert(s.converged);
        assert(s.woodburyActive);
    }
}

void benchmarkKnobAutomationStress()
{
    constexpr double kFs = 48000.0;
    constexpr std::size_t kBs = 128;
    constexpr std::size_t kTotalSamples = 24000; // 0.5 s = 187.5 blocks -> 187 blocks = 23936, or 188 blocks = 24064; use 24064 or exact 24000 (187*128 + 64)
    std::vector<double> input(kTotalSamples, 0.0);
    std::vector<double> output(kTotalSamples, 0.0);
    fillGuitarLikeSignal(input, kFs, 0.85);

    Tweaker40Amp amp;
    auto cfg = Tweaker40AmpControls::withNominalPluginCalibration();
    cfg.preamp.voicing = VoicingMode::BRIT;
    cfg.preamp.hot = true;
    cfg.preamp.gain = 0.75;
    cfg.preamp.treble = 0.6;
    cfg.preamp.mid = 0.5;
    cfg.preamp.bass = 0.5;
    cfg.preamp.master = 0.65;
    cfg.fxLoop.loopActive = true;
    cfg.fxLoop.level = FxLoopLevel::Line;
    cfg.powerAmp.mode = PowerMode::Modern;
    assert(amp.prepare(kFs, cfg) == SolveStatus::Ok);
    for (std::size_t w = 0; w < 64; ++w) {
        double warm = 0.0;
        assert(amp.processSample(input[w % input.size()], warm) == SolveStatus::Ok);
    }

    RealtimeSafetyMonitor monitor;
    monitor.prepare(kFs, kBs);

    double totalMs = 0.0;
    std::size_t totalNonFinite = 0;
    std::size_t allocationChanges = 0;
    std::size_t offset = 0;
    std::size_t blockIdx = 0;

    while (offset < kTotalSamples) {
        const std::size_t n = std::min(kBs, kTotalSamples - offset);
        const double phase = static_cast<double>(blockIdx) / 188.0;
        // Continuous knob automation across gain/EQ/master.
        cfg.preamp.gain = 0.45 + 0.45 * std::sin(2.0 * std::numbers::pi * phase);
        cfg.preamp.treble = 0.35 + 0.35 * std::cos(2.0 * std::numbers::pi * phase);
        cfg.preamp.mid = 0.40 + 0.30 * std::sin(4.0 * std::numbers::pi * phase);
        cfg.preamp.master = 0.55 + 0.25 * std::cos(2.0 * std::numbers::pi * phase);

        const auto heapBefore = heapUsage();
        monitor.beginBlock(n);
        const bool ctrlOk = amp.setControls(cfg);
        const auto st = amp.processBlock(input.data() + offset, output.data() + offset, n);
        std::size_t nf = (ctrlOk && st == SolveStatus::Ok) ? 0 : 1;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(output[offset + i]))
                ++nf;
        }
        monitor.endBlock(nf);
        allocationChanges += heapUsage() != heapBefore;

        totalMs += monitor.lastMetrics().blockDurationMicros * 1e-3;
        totalNonFinite += nf;
        offset += n;
        ++blockIdx;
    }

    const double audioMs = (static_cast<double>(kTotalSamples) / kFs) * 1000.0;
    const double rtFactor = (totalMs > 0.0) ? (audioMs / totalMs) : 0.0;
    const bool woodburyAll = amp.preamp().isWoodburyActive() &&
                             amp.fxLoop().isWoodburyActive() &&
                             amp.powerAmp().isWoodburyActive();

    const BenchSummary s{
        "Tweaker40Amp_AutomationStress",
        kFs,
        kBs,
        kTotalSamples,
        totalMs,
        audioMs,
        rtFactor,
        monitor.meanCpuLoadPercent(),
        monitor.maxCpuLoadPercent(),
        monitor.overrunCount(),
        allocationChanges,
        totalNonFinite,
        woodburyAll,
        amp.lastConverged(),
    };
    printSummary(s);

    assert(s.allocFailures == 0);
    assert(s.nonFinite == 0);
    assert(amp.lastNonFiniteCount() == 0);
    assert(s.converged);
    assert(s.woodburyActive);
}

} // namespace

int main()
{
    testRealtimeSafetyMonitor();
    benchmarkSingleStagesAndFullAmp();
    benchmarkKnobAutomationStress();
    std::cout << "All AmpRealtimeBenchmark checks passed.\n";
    return 0;
}
