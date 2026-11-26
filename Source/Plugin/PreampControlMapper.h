#pragma once

#ifndef TWEAKER40_MATH_PLUGIN
#include "Amp/Tweaker40Amp.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tweaker40::plugin {

// SW6 tone stack voicing selector (TWEAKER40-PRE PRE1 PCB), matching tweaker40::amp::VoicingMode.
enum class VoicingMode : std::uint8_t {
    USA = 0, // SW6 3L-2L closed: C11||C5 in series with C10, 89k slope (R10+R2)
    AC = 1,  // SW6 center open: C10+C5 series, 89k slope (R10+R2)
    BRIT = 2 // SW6 1L-2L, 1R-2R closed: C5 and R10 bypassed, 470p + 33k slope (R2)
};

// Lock-free snapshot of APVTS raw parameter values.
struct RawParameterSnapshot {
    float gain = 0.5f;
    float master = 0.5f;
    float bass = 0.5f;
    float mid = 0.5f;
    float treble = 0.5f;
    float tight = 0.0f;
    float bright = 0.0f;
    float deep = 0.0f;
    float vintageModern = 0.0f; // 0 = Vintage, 1 = Modern
    float voicing = 0.0f;       // 0 = USA, 1 = AC, 2 = BRIT
    float cleanHot = 0.0f;      // 0 = Clean, 1 = Hot
    float midCut = 0.0f;        // PRE2 Normal/Mid Cut
};

// Validated preamp control and switch/relay states mapped from APVTS against TWEAKER40-PRE.
struct PreampMappedControls {
    // Normalized, smoothed pot targets in [0.0, 1.0] (taper law handled downstream in amp layer).
    double gain = 0.5;   // PRE1 VR2 (05A1M)
    double master = 0.5; // PRE1 VR7 (05A1M)
    double bass = 0.5;   // PRE1 VR3 (05A1M)
    double mid = 0.5;    // PRE1 VR4 (B25K)
    double treble = 0.5; // PRE1 VR5 (B250K)

    // Switch & relay truth-table states.
    bool tight = false;             // Raw tight parameter
    bool deep = false;              // Raw deep parameter
    bool effectiveTight = false;    // SW5: tight && !deep (deep overrides tight -> DEEP)
    bool tightDeepConflict = false; // True when both tight and deep are true (deep priority applied)
    bool bright = false;            // SW4: true = BRIGHT (R11 shorted, C12 across VR2), false = NORMAL
    bool hot = false;               // Clean/Hot: false = CLEAN, true = HOT
    bool rl3Energized = true;       // PRE1 RL3 coil: energized in CLEAN (R24=150k), de-energized in HOT
    bool rl2Energized = false;      // PRE1 RL2 coil: de-energized in CLEAN (R27=220k), energized in HOT (R20=4M7)
    VoicingMode voicing = VoicingMode::USA; // SW6 voicing selector
    bool modern = false;            // POWER RL2 coil: false = VINTAGE (de-energized), true = MODERN (energized)
    bool midCutEq = false;          // PRE2 RL1 coil: false = BYPASS, true = MID_CUT_ACTIVE
};

// Pure C++20, allocation-free parameter mapper + one-pole pot smoother for Tweaker40DSP.
class PreampControlMapper {
public:
    static constexpr double kDefaultSmoothingTimeSeconds = 0.015;

    void prepare(double sampleRateHz,
                 double smoothingTimeSeconds = kDefaultSmoothingTimeSeconds) noexcept
    {
        sampleRate_ = (std::isfinite(sampleRateHz) && sampleRateHz > 0.0) ? sampleRateHz : 44100.0;
        smoothingTimeSeconds_ =
            (std::isfinite(smoothingTimeSeconds) && smoothingTimeSeconds > 0.0)
                ? smoothingTimeSeconds
                : 0.0;

        if (smoothingTimeSeconds_ <= 0.0) {
            onePoleCoeff_ = 1.0;
        } else {
            onePoleCoeff_ = std::clamp(
                1.0 - std::exp(-1.0 / (sampleRate_ * smoothingTimeSeconds_)),
                0.0,
                1.0);
        }
    }

    void reset() noexcept
    {
        controls_ = PreampMappedControls{};
    }

    void snapTo(const RawParameterSnapshot& snapshot) noexcept
    {
        controls_ = mapImmediate(snapshot);
    }

    const PreampMappedControls& update(const RawParameterSnapshot& snapshot,
                                       int numSamples = 1) noexcept
    {
        const PreampMappedControls target = mapImmediate(snapshot);

        // Discrete switches and relays apply immediately without interpolation.
        controls_.tight = target.tight;
        controls_.deep = target.deep;
        controls_.effectiveTight = target.effectiveTight;
        controls_.tightDeepConflict = target.tightDeepConflict;
        controls_.bright = target.bright;
        controls_.hot = target.hot;
        controls_.rl3Energized = target.rl3Energized;
        controls_.rl2Energized = target.rl2Energized;
        controls_.voicing = target.voicing;
        controls_.modern = target.modern;
        controls_.midCutEq = target.midCutEq;

        if (numSamples <= 0)
            return controls_;

        const double alpha = (onePoleCoeff_ >= 1.0)
            ? 1.0
            : std::clamp(1.0 - std::pow(1.0 - onePoleCoeff_, static_cast<double>(numSamples)),
                         0.0,
                         1.0);

        controls_.gain = stepOnePole(controls_.gain, target.gain, alpha);
        controls_.master = stepOnePole(controls_.master, target.master, alpha);
        controls_.bass = stepOnePole(controls_.bass, target.bass, alpha);
        controls_.mid = stepOnePole(controls_.mid, target.mid, alpha);
        controls_.treble = stepOnePole(controls_.treble, target.treble, alpha);
        return controls_;
    }

    [[nodiscard]] static PreampMappedControls mapImmediate(
        const RawParameterSnapshot& snapshot) noexcept
    {
        PreampMappedControls mapped;
        mapped.gain = sanitizeUnit(snapshot.gain, 0.5);
        mapped.master = sanitizeUnit(snapshot.master, 0.5);
        mapped.bass = sanitizeUnit(snapshot.bass, 0.5);
        mapped.mid = sanitizeUnit(snapshot.mid, 0.5);
        mapped.treble = sanitizeUnit(snapshot.treble, 0.5);

        mapped.tight = sanitizeBool(snapshot.tight);
        mapped.deep = sanitizeBool(snapshot.deep);
        // Hardware SW5 is a single SPDT (TIGHT vs DEEP); deep takes priority to resolve APVTS overlap.
        mapped.tightDeepConflict = mapped.tight && mapped.deep;
        mapped.effectiveTight = mapped.tight && !mapped.deep;

        mapped.bright = sanitizeBool(snapshot.bright);

        mapped.hot = sanitizeBool(snapshot.cleanHot);
        mapped.rl3Energized = !mapped.hot; // TWEAKER40-PRE RL3: energized in CLEAN, de-energized in HOT
        mapped.rl2Energized = mapped.hot;  // TWEAKER40-PRE RL2: de-energized in CLEAN, energized in HOT

        mapped.voicing = sanitizeVoicing(snapshot.voicing);

        mapped.modern = sanitizeBool(snapshot.vintageModern);
        mapped.midCutEq = sanitizeBool(snapshot.midCut);

        return mapped;
    }

#ifndef TWEAKER40_MATH_PLUGIN
    [[nodiscard]] static tweaker40::amp::Tweaker40AmpControls toAmpControls(
        const PreampMappedControls& mapped,
        const tweaker40::amp::FxLoopControls& fxLoop = {},
        const tweaker40::amp::PowerAmpControls& powerAmp = {},
        double inputScaleVolts = 1.0,
        double outputScale = 1.0) noexcept
    {
        tweaker40::amp::Tweaker40AmpControls controls;
        controls.preamp.gain = mapped.gain;
        controls.preamp.master = mapped.master;
        controls.preamp.bass = mapped.bass;
        controls.preamp.mid = mapped.mid;
        controls.preamp.treble = mapped.treble;
        controls.preamp.tight = mapped.tight;
        controls.preamp.deep = mapped.deep;
        controls.preamp.bright = mapped.bright;
        controls.preamp.hot = mapped.hot;
        controls.preamp.voicing = toAmpVoicing(mapped.voicing);
        controls.preamp.midCutEq = mapped.midCutEq;

        controls.fxLoop = fxLoop;
        controls.powerAmp = powerAmp;
        controls.powerAmp.mode = mapped.modern
            ? tweaker40::amp::PowerMode::Modern
            : tweaker40::amp::PowerMode::Vintage;
        controls.inputScaleVolts =
            (std::isfinite(inputScaleVolts) && inputScaleVolts >= 0.0) ? inputScaleVolts : 1.0;
        controls.outputScale =
            (std::isfinite(outputScale) && outputScale >= 0.0) ? outputScale : 1.0;
        return controls;
    }
#endif

    [[nodiscard]] const PreampMappedControls& controls() const noexcept { return controls_; }
    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }
    [[nodiscard]] double smoothingTimeSeconds() const noexcept { return smoothingTimeSeconds_; }
    [[nodiscard]] double onePoleCoeff() const noexcept { return onePoleCoeff_; }

private:
    [[nodiscard]] static double sanitizeUnit(float value, double fallback) noexcept
    {
        if (!std::isfinite(value))
            return fallback;
        return std::clamp(static_cast<double>(value), 0.0, 1.0);
    }

    [[nodiscard]] static bool sanitizeBool(float value) noexcept
    {
        return std::isfinite(value) && value >= 0.5f;
    }

    [[nodiscard]] static VoicingMode sanitizeVoicing(float value) noexcept
    {
        if (!std::isfinite(value))
            return VoicingMode::USA;
        const long idx = std::clamp(std::lround(static_cast<double>(value)), 0L, 2L);
        return static_cast<VoicingMode>(idx);
    }

#ifndef TWEAKER40_MATH_PLUGIN
    [[nodiscard]] static tweaker40::amp::VoicingMode toAmpVoicing(VoicingMode mode) noexcept
    {
        switch (mode) {
        case VoicingMode::USA: return tweaker40::amp::VoicingMode::USA;
        case VoicingMode::AC: return tweaker40::amp::VoicingMode::AC;
        case VoicingMode::BRIT: return tweaker40::amp::VoicingMode::BRIT;
        }
        return tweaker40::amp::VoicingMode::USA;
    }
#endif

    [[nodiscard]] static double stepOnePole(double current, double target, double alpha) noexcept
    {
        return std::clamp(current + alpha * (target - current), 0.0, 1.0);
    }

    PreampMappedControls controls_{};
    double sampleRate_ = 44100.0;
    double smoothingTimeSeconds_ = kDefaultSmoothingTimeSeconds;
    double onePoleCoeff_ = 1.0;
};

} // namespace tweaker40::plugin
