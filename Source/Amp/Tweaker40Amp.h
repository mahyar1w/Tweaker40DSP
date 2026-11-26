#pragma once

#include "Amp/FxLoopStage.h"
#include "Amp/PowerAmpStage.h"
#include "Amp/PreampStage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace tweaker40::amp {

struct Tweaker40AmpControls {
    static constexpr double kNominalGuitarDiInputScaleVolts = 0.15;
    static constexpr double kNominalSpeakerHeadroomOutputScale = 0.035;

    PreampControls preamp{};
    FxLoopControls fxLoop{};
    PowerAmpControls powerAmp{};
    double inputScaleVolts = 1.0; // Uncalibrated explicit scaling multiplier (calibrated/flagged in Wave 6)
    double outputScale = 1.0;     // Uncalibrated explicit output scaling multiplier

    static constexpr Tweaker40AmpControls withNominalPluginCalibration(Tweaker40AmpControls c) noexcept;
};

constexpr Tweaker40AmpControls Tweaker40AmpControls::withNominalPluginCalibration(Tweaker40AmpControls c = {}) noexcept
{
    c.inputScaleVolts = kNominalGuitarDiInputScaleVolts;
    c.outputScale = kNominalSpeakerHeadroomOutputScale;
    return c;
}

inline bool controlsEqual(const Tweaker40AmpControls& a, const Tweaker40AmpControls& b) noexcept
{
    return controlsEqual(a.preamp, b.preamp) &&
           controlsEqual(a.fxLoop, b.fxLoop) &&
           controlsEqual(a.powerAmp, b.powerAmp) &&
           std::abs(a.inputScaleVolts - b.inputScaleVolts) <= 0.0 &&
           std::abs(a.outputScale - b.outputScale) <= 0.0;
}

// JUCE-free full Tweaker 40 cascade: PreampStage -> FxLoopStage (coupled to PowerAmp B_PLUS_PI) -> PowerAmpStage.
class Tweaker40Amp {
public:
    Tweaker40Amp() = default;
    Tweaker40Amp(const Tweaker40Amp&) = delete;
    Tweaker40Amp& operator=(const Tweaker40Amp&) = delete;
    Tweaker40Amp(Tweaker40Amp&&) = delete;
    Tweaker40Amp& operator=(Tweaker40Amp&&) = delete;

    tweaker40::circuit::SolveStatus prepare(
        double sampleRateHz,
        const Tweaker40AmpControls& controls = {},
        tweaker40::circuit::IntegrationMethod method = tweaker40::circuit::IntegrationMethod::Trapezoidal,
        tweaker40::circuit::devices::Koren12AX7Params triodeParams = {},
        tweaker40::circuit::devices::OpAmpNE5532Params opAmpParams = {},
        tweaker40::circuit::devices::Koren6L6Params pentodeParams = {})
    {
        prepared_ = false;
        controlsApplied_ = false;
        lastConverged_ = false;
        lastNonFiniteCount_ = 0;

        if (!std::isfinite(sampleRateHz) || !hasFiniteScales(controls))
            return tweaker40::circuit::SolveStatus::NonFinite;
        if (sampleRateHz <= 0.0 || !hasValidScales(controls))
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        const auto preStatus = preamp_.prepare(
            sampleRateHz,
            controls.preamp,
            PreampSchematicValues::kDefaultLoadOhms,
            method,
            triodeParams,
            opAmpParams);
        if (preStatus != tweaker40::circuit::SolveStatus::Ok)
            return preStatus;

        const auto pwrStatus = powerAmp_.prepare(
            sampleRateHz,
            controls.powerAmp,
            method,
            triodeParams,
            pentodeParams);
        if (pwrStatus != tweaker40::circuit::SolveStatus::Ok)
            return pwrStatus;

        FxLoopControls fxControls = controls.fxLoop;
        fxControls.bPlusPiVolts = powerAmp_.bPlusPiVolts();
        const auto fxStatus = fxLoop_.prepare(
            sampleRateHz,
            fxControls,
            FxLoopUncertainDefaults::kDefaultPiLoadOhms,
            method,
            triodeParams,
            opAmpParams);
        if (fxStatus != tweaker40::circuit::SolveStatus::Ok)
            return fxStatus;

        controls_ = controls;
        controls_.fxLoop.bPlusPiVolts = powerAmp_.bPlusPiVolts();
        prevBPlusPi_ = controls_.fxLoop.bPlusPiVolts;
        controlsApplied_ = true;
        prepared_ = true;
        lastConverged_ = true;
        return tweaker40::circuit::SolveStatus::Ok;
    }

    tweaker40::circuit::SolveStatus solveDcOperatingPoint() noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        const auto s1 = preamp_.solveDcOperatingPoint();
        const auto s3 = powerAmp_.solveDcOperatingPoint();
        const double bp = powerAmp_.bPlusPiVolts();
        if (std::abs(bp - prevBPlusPi_) > 1e-12) {
            (void)fxLoop_.setBPlusPiVolts(bp);
            prevBPlusPi_ = bp;
        }
        const auto s2 = fxLoop_.solveDcOperatingPoint();
        controls_.fxLoop.bPlusPiVolts = powerAmp_.bPlusPiVolts();
        prevBPlusPi_ = controls_.fxLoop.bPlusPiVolts;

        const auto worst = worstStatus(s1, s2, s3);
        lastConverged_ = (worst == tweaker40::circuit::SolveStatus::Ok);
        if (worst == tweaker40::circuit::SolveStatus::NonFinite)
            ++lastNonFiniteCount_;
        return worst;
    }

    tweaker40::circuit::SolveStatus resetToDc() noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        lastNonFiniteCount_ = 0;
        preamp_.resetState();
        const auto s1 = preamp_.solveDcOperatingPoint();
        const auto s3 = powerAmp_.resetToDc();
        const double bp = powerAmp_.bPlusPiVolts();
        if (std::abs(bp - prevBPlusPi_) > 1e-12) {
            (void)fxLoop_.setBPlusPiVolts(bp);
            prevBPlusPi_ = bp;
        }
        const auto s2 = fxLoop_.resetToDc();
        controls_.fxLoop.bPlusPiVolts = powerAmp_.bPlusPiVolts();
        prevBPlusPi_ = controls_.fxLoop.bPlusPiVolts;

        const auto worst = worstStatus(s1, s2, s3);
        lastConverged_ = (worst == tweaker40::circuit::SolveStatus::Ok);
        if (worst == tweaker40::circuit::SolveStatus::NonFinite)
            ++lastNonFiniteCount_;
        return worst;
    }

    bool setControls(const Tweaker40AmpControls& controls) noexcept
    {
        if (!prepared_ || !hasFiniteScales(controls) || !hasValidScales(controls))
            return false;
        if (controlsApplied_ && controlsEqual(controls_, controls))
            return true;

        const Tweaker40AmpControls prev = controls_;
        if (!preamp_.setControls(controls.preamp) ||
            !powerAmp_.setControls(controls.powerAmp) ||
            !fxLoop_.setControls(controls.fxLoop)) {
            (void)preamp_.setControls(prev.preamp);
            (void)powerAmp_.setControls(prev.powerAmp);
            (void)fxLoop_.setControls(prev.fxLoop);
            return false;
        }

        controls_ = controls;
        prevBPlusPi_ = fxLoop_.controls().bPlusPiVolts;
        controlsApplied_ = true;
        return true;
    }

    tweaker40::circuit::SolveStatus processSample(double inputSample, double& outputSample) noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            outputSample = 0.0;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        if (!std::isfinite(inputSample)) {
            lastConverged_ = false;
            ++lastNonFiniteCount_;
            const double lastSafe = powerAmp_.speakerOutVolts() * controls_.outputScale;
            outputSample = std::isfinite(lastSafe) ? lastSafe : 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }

        const double scaledIn = inputSample * controls_.inputScaleVolts;
        if (!std::isfinite(scaledIn)) {
            lastConverged_ = false;
            ++lastNonFiniteCount_;
            const double lastSafe = powerAmp_.speakerOutVolts() * controls_.outputScale;
            outputSample = std::isfinite(lastSafe) ? lastSafe : 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }

        double preOut = 0.0;
        const auto s1 = preamp_.processSample(scaledIn, preOut);

        const double bp = powerAmp_.bPlusPiVolts();
        if (std::abs(bp - prevBPlusPi_) > 1e-12) {
            (void)fxLoop_.setBPlusPiVolts(bp);
            prevBPlusPi_ = bp;
        }

        double fxOut = 0.0;
        const auto s2 = fxLoop_.processSample(preOut, fxOut);

        double spkOut = 0.0;
        const auto s3 = powerAmp_.processSample(fxOut, spkOut);

        const double scaledOut = spkOut * controls_.outputScale;
        const auto worst = worstStatus(s1, s2, s3);

        if (!std::isfinite(scaledOut)) {
            ++lastNonFiniteCount_;
            lastConverged_ = false;
            outputSample = 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }
        if (worst == tweaker40::circuit::SolveStatus::NonFinite)
            ++lastNonFiniteCount_;

        lastConverged_ = (worst == tweaker40::circuit::SolveStatus::Ok);
        outputSample = scaledOut;
        return worst;
    }

    double processSample(double inputSample) noexcept
    {
        double out = 0.0;
        (void)processSample(inputSample, out);
        return out;
    }

    tweaker40::circuit::SolveStatus processBlock(std::span<const double> inputSamples,
                                                 std::span<double> outputSamples) noexcept
    {
        if (!prepared_ || inputSamples.size() != outputSamples.size()) {
            std::fill(outputSamples.begin(), outputSamples.end(), 0.0);
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        auto worst = tweaker40::circuit::SolveStatus::Ok;
        for (std::size_t i = 0; i < inputSamples.size(); ++i) {
            const auto st = processSample(inputSamples[i], outputSamples[i]);
            if (st != tweaker40::circuit::SolveStatus::Ok)
                worst = st;
        }
        return worst;
    }

    tweaker40::circuit::SolveStatus processBlock(const double* inputSamples,
                                                 double* outputSamples,
                                                 std::size_t numSamples) noexcept
    {
        if (numSamples == 0)
            return prepared_ ? tweaker40::circuit::SolveStatus::Ok : tweaker40::circuit::SolveStatus::InvalidTopology;
        if (inputSamples == nullptr || outputSamples == nullptr) {
            if (outputSamples != nullptr)
                std::fill(outputSamples, outputSamples + numSamples, 0.0);
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        return processBlock(std::span<const double>(inputSamples, numSamples),
                            std::span<double>(outputSamples, numSamples));
    }

    PreampStage& preamp() noexcept { return preamp_; }
    const PreampStage& preamp() const noexcept { return preamp_; }
    FxLoopStage& fxLoop() noexcept { return fxLoop_; }
    const FxLoopStage& fxLoop() const noexcept { return fxLoop_; }
    PowerAmpStage& powerAmp() noexcept { return powerAmp_; }
    const PowerAmpStage& powerAmp() const noexcept { return powerAmp_; }

    bool isPrepared() const noexcept { return prepared_; }
    bool lastConverged() const noexcept { return lastConverged_; }
    std::size_t lastNonFiniteCount() const noexcept { return lastNonFiniteCount_; }
    const Tweaker40AmpControls& controls() const noexcept { return controls_; }

private:
    static bool hasFiniteScales(const Tweaker40AmpControls& c) noexcept
    {
        return std::isfinite(c.inputScaleVolts) && std::isfinite(c.outputScale);
    }

    static bool hasValidScales(const Tweaker40AmpControls& c) noexcept
    {
        return c.inputScaleVolts >= 0.0 && c.outputScale >= 0.0;
    }

    static tweaker40::circuit::SolveStatus worstStatus(
        tweaker40::circuit::SolveStatus a,
        tweaker40::circuit::SolveStatus b,
        tweaker40::circuit::SolveStatus c) noexcept
    {
        auto rank = [](tweaker40::circuit::SolveStatus s) noexcept -> int {
            switch (s) {
            case tweaker40::circuit::SolveStatus::Ok: return 0;
            case tweaker40::circuit::SolveStatus::ConvergenceFailed: return 1;
            case tweaker40::circuit::SolveStatus::Singular: return 2;
            case tweaker40::circuit::SolveStatus::InvalidTopology: return 3;
            case tweaker40::circuit::SolveStatus::NonFinite: return 4;
            }
            return 4;
        };
        auto worse = a;
        if (rank(b) > rank(worse))
            worse = b;
        if (rank(c) > rank(worse))
            worse = c;
        return worse;
    }

    PreampStage preamp_;
    FxLoopStage fxLoop_;
    PowerAmpStage powerAmp_;
    Tweaker40AmpControls controls_{};
    double prevBPlusPi_ = FxLoopUncertainDefaults::kNominalBPlusPiVolts;
    std::size_t lastNonFiniteCount_ = 0;
    bool prepared_ = false;
    bool controlsApplied_ = false;
    bool lastConverged_ = false;
};

} // namespace tweaker40::amp
