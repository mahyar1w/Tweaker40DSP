#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#include <xmmintrin.h>
#define TWEAKER40_DSP_HAS_SSE_MXCSR 1
#else
#define TWEAKER40_DSP_HAS_SSE_MXCSR 0
#endif

namespace tweaker40::dsp {

struct RealtimeBlockMetrics {
    double blockDurationMicros = 0.0;
    double blockBudgetMicros = 0.0;
    double cpuLoadPercent = 0.0;
    std::size_t numSamples = 0;
    std::size_t allocationsDetected = 0;
    std::size_t nonFiniteDetected = 0;
    bool overrun = false;
    bool flushToZeroActive = false;
};

// JUCE-free, allocation-free, lock-free audio-thread telemetry and safety monitor.
class RealtimeSafetyMonitor {
public:
    void prepare(double sampleRateHz, std::size_t maxBlockSize) noexcept
    {
        sampleRateHz_ = (std::isfinite(sampleRateHz) && sampleRateHz > 0.0) ? sampleRateHz : 0.0;
        maxBlockSize_ = maxBlockSize;
        reset();
    }

    void reset() noexcept
    {
        lastMetrics_ = RealtimeBlockMetrics{};
        maxCpuLoadPercent_ = 0.0;
        cumulativeCpuLoadPercent_ = 0.0;
        blockCount_ = 0;
        overrunCount_ = 0;
        allocationFailureCount_ = 0;
        nonFiniteCount_ = 0;
        blockStartTime_ = {};
        blockStartSamples_ = 0;
        inBlock_ = false;
    }

    void beginBlock(std::size_t numSamples) noexcept
    {
        blockStartSamples_ = numSamples;
        inBlock_ = true;
        blockStartTime_ = std::chrono::steady_clock::now();
    }

    void endBlock(std::size_t nonFiniteCount = 0) noexcept
    {
        const auto endTime = std::chrono::steady_clock::now();
        if (!inBlock_) {
            nonFiniteCount_ += nonFiniteCount;
            return;
        }
        inBlock_ = false;
        const double elapsedMicros =
            std::chrono::duration<double, std::micro>(endTime - blockStartTime_).count();
        recordBlock(blockStartSamples_, elapsedMicros, 0, nonFiniteCount);
    }

    void recordBlock(std::size_t numSamples,
                     double elapsedMicros,
                     std::size_t allocBytes = 0,
                     std::size_t nonFiniteCount = 0) noexcept
    {
        const double safeElapsedMicros = (std::isfinite(elapsedMicros) && elapsedMicros >= 0.0) ? elapsedMicros : 0.0;
        const double budgetMicros =
            (sampleRateHz_ > 0.0 && numSamples > 0) ? (static_cast<double>(numSamples) * 1.0e6 / sampleRateHz_) : 0.0;
        const double cpuLoadPercent = (budgetMicros > 0.0) ? ((safeElapsedMicros / budgetMicros) * 100.0) : 0.0;
        const bool overrun = (budgetMicros > 0.0) && (safeElapsedMicros > budgetMicros);

        lastMetrics_.blockDurationMicros = safeElapsedMicros;
        lastMetrics_.blockBudgetMicros = budgetMicros;
        lastMetrics_.cpuLoadPercent = cpuLoadPercent;
        lastMetrics_.numSamples = numSamples;
        lastMetrics_.allocationsDetected = allocBytes;
        lastMetrics_.nonFiniteDetected = nonFiniteCount;
        lastMetrics_.overrun = overrun;
        lastMetrics_.flushToZeroActive = hasFlushToZeroEnabled();

        maxCpuLoadPercent_ = std::max(maxCpuLoadPercent_, cpuLoadPercent);
        cumulativeCpuLoadPercent_ += cpuLoadPercent;
        ++blockCount_;
        if (overrun)
            ++overrunCount_;
        if (allocBytes > 0)
            ++allocationFailureCount_;
        nonFiniteCount_ += nonFiniteCount;
    }

    [[nodiscard]] RealtimeBlockMetrics lastMetrics() const noexcept { return lastMetrics_; }
    [[nodiscard]] double maxCpuLoadPercent() const noexcept { return maxCpuLoadPercent_; }
    [[nodiscard]] double meanCpuLoadPercent() const noexcept
    {
        return (blockCount_ > 0) ? (cumulativeCpuLoadPercent_ / static_cast<double>(blockCount_)) : 0.0;
    }
    [[nodiscard]] std::size_t overrunCount() const noexcept { return overrunCount_; }
    [[nodiscard]] std::size_t allocationFailureCount() const noexcept { return allocationFailureCount_; }
    [[nodiscard]] std::size_t nonFiniteCount() const noexcept { return nonFiniteCount_; }
    [[nodiscard]] std::size_t maxBlockSize() const noexcept { return maxBlockSize_; }

    [[nodiscard]] bool hasFlushToZeroEnabled() const noexcept
    {
#if TWEAKER40_DSP_HAS_SSE_MXCSR
        const unsigned int mxcsr = _mm_getcsr();
        // Check SSE MXCSR FTZ (bit 15 = 0x8000) or DAZ (bit 6 = 0x0040).
        return (mxcsr & 0x8040u) != 0u;
#elif defined(__aarch64__)
        unsigned long long fpcr = 0;
        __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
        return (fpcr & (1ULL << 24)) != 0ULL;
#else
        return false;
#endif
    }

private:
    double sampleRateHz_ = 0.0;
    std::size_t maxBlockSize_ = 0;
    RealtimeBlockMetrics lastMetrics_{};
    double maxCpuLoadPercent_ = 0.0;
    double cumulativeCpuLoadPercent_ = 0.0;
    std::size_t blockCount_ = 0;
    std::size_t overrunCount_ = 0;
    std::size_t allocationFailureCount_ = 0;
    std::size_t nonFiniteCount_ = 0;
    std::chrono::steady_clock::time_point blockStartTime_{};
    std::size_t blockStartSamples_ = 0;
    bool inBlock_ = false;
};

} // namespace tweaker40::dsp
