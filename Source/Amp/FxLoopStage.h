#pragma once

#include "Circuit/Core/LinearMna.h"
#include "Circuit/Devices/OpAmpNE5532.h"
#include "Circuit/Devices/Triode12AX7.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace tweaker40::amp {

// POWER PCB SW1 FX Loop send/return level selector.
enum class FxLoopLevel {
    Instrument = 0,
    Line = 1,
};

// Immutable component values transcribed from TWEAKER40-POWER (2/2, 2011.05.20, POWER PCB grids C1-D4).
struct FxLoopSchematicValues {
    // Input & U3 opto-mute (CN5.1 -> R58 -> U3 -> C36 -> V3A_G)
    static constexpr double kR58Ohms = 10e3;
    static constexpr double kC36Farads = 0.01e-6;

    // V-3 Send Cathode Follower (V3A: P=6, G=7, K=8)
    static constexpr double kR28Ohms = 4.7e3;
    static constexpr double kC25Farads = 10e-6;
    static constexpr double kR40Ohms = 560.0;
    static constexpr double kR66Ohms = 33e3;
    static constexpr double kR60Ohms = 1e6;
    static constexpr double kC26Farads = 0.22e-6;

    // RL1 bypass & SW1 send attenuator
    static constexpr double kR29Ohms = 470e3;
    static constexpr double kR23Ohms = 220e3;
    static constexpr double kR11Ohms = 470e3;
    static constexpr double kR18Ohms = 22e3;

    // U2A NE5532N send buffer (REF=AGND)
    static constexpr double kC8Farads = 0.1e-6;
    static constexpr double kR1Ohms = 470e3;
    static constexpr double kR6Ohms = 1e3;
    static constexpr double kR4Ohms = 100.0;
    static constexpr double kC1Farads = 22e-6;
    static constexpr double kR17Ohms = 220e3;

    // U2B NE5532N return buffer (REF=BIAS_18V=+18V)
    static constexpr double kR19Ohms = 10e3;
    static constexpr double kR20Ohms = 1e6;
    static constexpr double kC15Farads = 0.1e-6;
    static constexpr double kR9Ohms = 470e3;
    static constexpr double kR13Ohms = 1e3;
    static constexpr double kR10Ohms = 4.7e3;
    static constexpr double kC4Farads = 22e-6;
    static constexpr double kR14Ohms = 47e3;
    static constexpr double kC14Farads = 22e-12;
    static constexpr double kR16Ohms = 4.7e3;
    static constexpr double kC18Farads = 0.1e-6;
    static constexpr double kR39Ohms = 1e6;
    static constexpr double kR48Ohms = 470e3;

    // V-3 Return Anode-Follower (V3B: P=1, G=2, K=3) -> PI_IN_FROM_FX
    static constexpr double kC35Farads = 0.01e-6;
    static constexpr double kR54Ohms = 1e6;
    static constexpr double kR57Ohms = 1e3;
    static constexpr double kC45Farads = 22e-6;
    static constexpr double kR36Ohms = 100e3;
    static constexpr double kC30Farads = 0.047e-6;
    static constexpr double kR47Ohms = 470e3;
    static constexpr double kC32Farads = 22e-12;
    static constexpr double kR51Ohms = 10e3;

    static constexpr double kSwitchClosedOhms = 1e-3;
    static constexpr double kSwitchOpenOhms = 1e12;
};

// Tunable operating-point and uncertain parameters separated from immutable schematic values.
struct FxLoopUncertainDefaults {
    static constexpr double kNominalBPlusPiVolts = 415.3855; // Wave 4 B_PLUS_PI DC operating point
    static constexpr double kNominalOpAmpBiasVolts = 18.0;   // +18V mid-supply bias rail
    static constexpr double kU3UnmutedOhms = 1e12;           // H11F1 off-state resistance
    static constexpr double kU3MutedOhms = 100.0;            // H11F1 on-state resistance (CircuitData/fx_loop_v1.json)
    static constexpr double kLoopPatchOhms = 1e-3;           // Unplugged J2->J1 normalled tip patch
    static constexpr double kDefaultPiLoadOhms = 1e6;        // Wave 4 V-4 PI input load (R50=1M)
};

struct FxLoopControls {
    bool loopActive = false;                                             // POWER RL1: false = Bypass, true = Active
    FxLoopLevel level = FxLoopLevel::Instrument;                         // POWER SW1: Instrument vs Line
    bool muted = false;                                                  // U3 H11F1 opto-mute
    double bPlusPiVolts = FxLoopUncertainDefaults::kNominalBPlusPiVolts; // B_PLUS_PI into R28
    double opAmpBiasVolts = FxLoopUncertainDefaults::kNominalOpAmpBiasVolts;
};

inline bool controlsEqual(const FxLoopControls& a, const FxLoopControls& b) noexcept
{
    return a.loopActive == b.loopActive &&
           a.level == b.level &&
           a.muted == b.muted &&
           std::abs(a.bPlusPiVolts - b.bPlusPiVolts) <= 0.0 &&
           std::abs(a.opAmpBiasVolts - b.opAmpBiasVolts) <= 0.0;
}

// JUCE-free C++20 TWEAKER40-POWER FX Loop stage (U3 mute -> V3A cathode follower -> RL1/SW1/U2A/U2B -> V3B anode follower).
class FxLoopStage {
public:
    FxLoopStage() = default;
    FxLoopStage(const FxLoopStage&) = delete;
    FxLoopStage& operator=(const FxLoopStage&) = delete;
    FxLoopStage(FxLoopStage&&) = delete;
    FxLoopStage& operator=(FxLoopStage&&) = delete;

    tweaker40::circuit::SolveStatus prepare(
        double sampleRateHz,
        const FxLoopControls& controls = {},
        double loadOhms = FxLoopUncertainDefaults::kDefaultPiLoadOhms,
        tweaker40::circuit::IntegrationMethod method = tweaker40::circuit::IntegrationMethod::Trapezoidal,
        tweaker40::circuit::devices::Koren12AX7Params triodeParams = {},
        tweaker40::circuit::devices::OpAmpNE5532Params opAmpParams = {})
    {
        prepared_ = false;
        controlsApplied_ = false;
        lastConverged_ = false;
        lastNonFiniteCount_ = 0;

        if (!std::isfinite(sampleRateHz) || !std::isfinite(loadOhms) || hasNonFiniteControl(controls))
            return tweaker40::circuit::SolveStatus::NonFinite;
        if (sampleRateHz <= 0.0 || loadOhms <= 0.0 || !isValidControlRange(controls))
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        const double dt = 1.0 / sampleRateHz;
        solver_.resetTopology();

        // Supplies & input source
        vBPlusPiIdx_ = solver_.addVoltageSource(kNodeBPlusPi, 0, controls.bPlusPiVolts);
        vBias18Idx_ = solver_.addVoltageSource(kNodeBias18, 0, controls.opAmpBiasVolts);
        vInIdx_ = solver_.addVoltageSource(kNodeFxIn, 0, 0.0);

        solver_.addResistor(kNodeBPlusPi, kNodeV3BPlus, FxLoopSchematicValues::kR28Ohms);
        solver_.addCapacitor(kNodeV3BPlus, 0, FxLoopSchematicValues::kC25Farads);

        // Input & U3 opto-mute
        solver_.addResistor(kNodeFxIn, kNodeFxMute, FxLoopSchematicValues::kR58Ohms);
        rU3MuteIdx_ = solver_.addResistor(kNodeFxMute, 0, FxLoopUncertainDefaults::kU3UnmutedOhms);
        solver_.addCapacitor(kNodeFxMute, kNodeV3aG, FxLoopSchematicValues::kC36Farads);

        // V3A send cathode follower & bootstrapped bias
        solver_.addResistor(kNodeV3aK, kNodeV3aKTap, FxLoopSchematicValues::kR40Ohms);
        solver_.addResistor(kNodeV3aKTap, 0, FxLoopSchematicValues::kR66Ohms);
        solver_.addResistor(kNodeV3aG, kNodeV3aKTap, FxLoopSchematicValues::kR60Ohms);
        solver_.addCapacitor(kNodeV3aK, kNodeFxSendRaw, FxLoopSchematicValues::kC26Farads);

        // RL1 bypass & SW1 send attenuator
        solver_.addResistor(kNodeFxSendRaw, kNodeRl13R, FxLoopSchematicValues::kR29Ohms);
        rRl1RightIdx_ = solver_.addResistor(kNodeRl13R, kNodeFxSum, FxLoopSchematicValues::kSwitchClosedOhms);
        rRl1LeftIdx_ = solver_.addResistor(kNodeFxSendDiv, 0, FxLoopSchematicValues::kSwitchClosedOhms);
        solver_.addResistor(kNodeFxSendRaw, kNodeFxSendDiv, FxLoopSchematicValues::kR23Ohms);
        solver_.addResistor(kNodeFxSendDiv, 0, FxLoopSchematicValues::kR11Ohms);
        solver_.addResistor(kNodeFxSendDiv, kNodeSw1Lvl, FxLoopSchematicValues::kR18Ohms);
        rSw1LvlIdx_ = solver_.addResistor(kNodeSw1Lvl, 0, FxLoopSchematicValues::kSwitchClosedOhms);

        // U2A send buffer (REF=AGND)
        solver_.addCapacitor(kNodeFxSendDiv, kNodeU2aInR1, FxLoopSchematicValues::kC8Farads);
        solver_.addResistor(kNodeU2aInR1, 0, FxLoopSchematicValues::kR1Ohms);
        solver_.addResistor(kNodeU2aInR1, kNodeU2aInp, FxLoopSchematicValues::kR6Ohms);
        solver_.addResistor(kNodeU2aOut, kNodeU2aR4C1, FxLoopSchematicValues::kR4Ohms);
        solver_.addCapacitor(kNodeU2aR4C1, kNodeFxSendJack, FxLoopSchematicValues::kC1Farads);
        solver_.addResistor(kNodeFxSendJack, 0, FxLoopSchematicValues::kR17Ohms);

        // J2->J1 normalled patch & U2B return buffer (REF=BIAS_18V)
        solver_.addResistor(kNodeFxSendJack, kNodeFxRetJack, FxLoopUncertainDefaults::kLoopPatchOhms);
        solver_.addResistor(kNodeFxRetJack, kNodeFxRetIn, FxLoopSchematicValues::kR19Ohms);
        solver_.addResistor(kNodeFxRetIn, 0, FxLoopSchematicValues::kR20Ohms);
        solver_.addCapacitor(kNodeFxRetIn, kNodeU2bInR9, FxLoopSchematicValues::kC15Farads);
        solver_.addResistor(kNodeU2bInR9, kNodeBias18, FxLoopSchematicValues::kR9Ohms);
        solver_.addResistor(kNodeU2bInR9, kNodeU2bInp, FxLoopSchematicValues::kR13Ohms);
        solver_.addResistor(kNodeU2bInn, kNodeU2bR10C4, FxLoopSchematicValues::kR10Ohms);
        solver_.addCapacitor(kNodeU2bR10C4, 0, FxLoopSchematicValues::kC4Farads);
        solver_.addResistor(kNodeU2bInn, kNodeU2bOut, FxLoopSchematicValues::kR14Ohms);
        solver_.addCapacitor(kNodeU2bInn, kNodeU2bOut, FxLoopSchematicValues::kC14Farads);
        solver_.addResistor(kNodeU2bOut, 0, FxLoopSchematicValues::kR16Ohms);
        solver_.addCapacitor(kNodeU2bOut, kNodeU2bOutAc, FxLoopSchematicValues::kC18Farads);
        solver_.addResistor(kNodeU2bOutAc, 0, FxLoopSchematicValues::kR39Ohms);
        solver_.addResistor(kNodeU2bOutAc, kNodeFxSum, FxLoopSchematicValues::kR48Ohms);

        // V3B return anode-follower recovery stage -> PI_IN_FROM_FX
        solver_.addCapacitor(kNodeFxSum, kNodeV3bG, FxLoopSchematicValues::kC35Farads);
        solver_.addResistor(kNodeV3bG, 0, FxLoopSchematicValues::kR54Ohms);
        solver_.addResistor(kNodeV3bK, 0, FxLoopSchematicValues::kR57Ohms);
        solver_.addCapacitor(kNodeV3bK, 0, FxLoopSchematicValues::kC45Farads);
        solver_.addResistor(kNodeV3BPlus, kNodeV3bP, FxLoopSchematicValues::kR36Ohms);
        solver_.addCapacitor(kNodeV3bP, kNodeFxOutAtten, FxLoopSchematicValues::kC30Farads);
        solver_.addResistor(kNodeFxOutAtten, kNodeFxSum, FxLoopSchematicValues::kR47Ohms);
        solver_.addCapacitor(kNodeFxOutAtten, kNodeFxSum, FxLoopSchematicValues::kC32Farads);
        solver_.addResistor(kNodeFxOutAtten, kNodePiInFromFx, FxLoopSchematicValues::kR51Ohms);
        solver_.addResistor(kNodePiInFromFx, 0, loadOhms);

        constexpr std::size_t dim = kNodeCount + kVoltageSourceCount;
        if (!v3a_.bind(kNodeV3BPlus - 1, kNodeV3aG - 1, kNodeV3aK - 1, dim, triodeParams) ||
            !v3b_.bind(kNodeV3bP - 1, kNodeV3bG - 1, kNodeV3bK - 1, dim, triodeParams) ||
            !u2a_.bind(kNodeU2aInp - 1, kNodeU2aOut - 1, kNodeU2aOut - 1, tweaker40::circuit::kGroundIndex, dim, opAmpParams) ||
            !u2b_.bind(kNodeU2bInp - 1, kNodeU2bInn - 1, kNodeU2bOut - 1, kNodeBias18 - 1, dim, opAmpParams)) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        solver_.addNonlinearStamp(v3a_.stamp());
        solver_.addNonlinearStamp(v3b_.stamp());
        solver_.addNonlinearStamp(u2a_.stamp());
        solver_.addNonlinearStamp(u2b_.stamp());

        auto transientConfig = solver_.newtonConfig();
        transientConfig.detectRepeatedTransientStates = true;
        solver_.setNewtonConfig(transientConfig);
        const auto prepStatus = solver_.prepare(kNodeCount, dt, method);
        if (prepStatus != tweaker40::circuit::SolveStatus::Ok)
            return prepStatus;
        if (solver_.dimension() != dim)
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        prepared_ = true;
        prevInputVolts_ = 0.0;
        if (!setControls(controls)) {
            prepared_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        return solveDcOperatingPoint();
    }

    tweaker40::circuit::SolveStatus solveDcOperatingPoint() noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        if (!solver_.setVoltageSourceValue(vBPlusPiIdx_, controls_.bPlusPiVolts) ||
            !solver_.setVoltageSourceValue(vBias18Idx_, controls_.opAmpBiasVolts) ||
            !solver_.setVoltageSourceValue(vInIdx_, 0.0)) {
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        const auto savedCfg = solver_.newtonConfig();
        auto dcCfg = savedCfg;
        dcCfg.maxIterations = std::max<std::size_t>(savedCfg.maxIterations, 250);
        dcCfg.maxVoltageStep = std::max(savedCfg.maxVoltageStep, 25.0);
        solver_.setNewtonConfig(dcCfg);
        const auto status = solver_.solveDc();
        solver_.setNewtonConfig(savedCfg);
        lastConverged_ = (status == tweaker40::circuit::SolveStatus::Ok);
        if (status == tweaker40::circuit::SolveStatus::NonFinite)
            ++lastNonFiniteCount_;
        return status;
    }

    tweaker40::circuit::SolveStatus resetToDc() noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        solver_.resetState();
        prevInputVolts_ = 0.0;
        lastNonFiniteCount_ = 0;
        return solveDcOperatingPoint();
    }

    bool setControls(const FxLoopControls& controls) noexcept
    {
        if (!prepared_ || hasNonFiniteControl(controls) || !isValidControlRange(controls))
            return false;
        if (controlsApplied_ && controlsEqual(controls_, controls))
            return true;

        const double rl1Ohms = switchOhms(!controls.loopActive);
        const double sw1Ohms = switchOhms(controls.level == FxLoopLevel::Instrument);
        const double u3Ohms = controls.muted
                                  ? FxLoopUncertainDefaults::kU3MutedOhms
                                  : FxLoopUncertainDefaults::kU3UnmutedOhms;

        const bool ok =
            solver_.setVoltageSourceValue(vBPlusPiIdx_, controls.bPlusPiVolts) &&
            solver_.setVoltageSourceValue(vBias18Idx_, controls.opAmpBiasVolts) &&
            solver_.setResistorValue(rRl1LeftIdx_, rl1Ohms) &&
            solver_.setResistorValue(rRl1RightIdx_, rl1Ohms) &&
            solver_.setResistorValue(rSw1LvlIdx_, sw1Ohms) &&
            solver_.setResistorValue(rU3MuteIdx_, u3Ohms);

        if (ok) {
            controls_ = controls;
            controlsApplied_ = true;
        }
        return ok;
    }

    bool setBPlusPiVolts(double bPlusPiVolts) noexcept
    {
        if (!prepared_ || !std::isfinite(bPlusPiVolts) || bPlusPiVolts <= 0.0)
            return false;
        if (std::abs(controls_.bPlusPiVolts - bPlusPiVolts) <= 0.0)
            return true;
        if (!solver_.setVoltageSourceValue(vBPlusPiIdx_, bPlusPiVolts))
            return false;
        controls_.bPlusPiVolts = bPlusPiVolts;
        return true;
    }

    tweaker40::circuit::SolveStatus processSample(double fxInVolts, double& outputVolts) noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            outputVolts = 0.0;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        if (!std::isfinite(fxInVolts)) {
            lastConverged_ = false;
            ++lastNonFiniteCount_;
            const double lastSafe = this->outputVolts();
            outputVolts = std::isfinite(lastSafe) ? lastSafe : 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }

        solver_.setVoltageSourceValue(vInIdx_, fxInVolts);
        auto status = solver_.stepTransient();
        if (status == tweaker40::circuit::SolveStatus::ConvergenceFailed)
            status = retrySteepNonlinearStep(fxInVolts);

        lastConverged_ = (status == tweaker40::circuit::SolveStatus::Ok);
        if (status == tweaker40::circuit::SolveStatus::Ok)
            prevInputVolts_ = fxInVolts;
        else if (status == tweaker40::circuit::SolveStatus::NonFinite)
            ++lastNonFiniteCount_;

        const double vOut = this->outputVolts();
        if (!std::isfinite(vOut)) {
            ++lastNonFiniteCount_;
            lastConverged_ = false;
            outputVolts = 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }
        outputVolts = vOut;
        return status;
    }

    double processSample(double fxInVolts) noexcept
    {
        double out = 0.0;
        (void)processSample(fxInVolts, out);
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

        auto worstStatus = tweaker40::circuit::SolveStatus::Ok;
        for (std::size_t i = 0; i < inputSamples.size(); ++i) {
            const auto st = processSample(inputSamples[i], outputSamples[i]);
            if (st != tweaker40::circuit::SolveStatus::Ok)
                worstStatus = st;
        }
        return worstStatus;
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

    bool isPrepared() const noexcept { return prepared_; }
    bool isWoodburyActive() const noexcept { return solver_.isWoodburyActive(); }
    bool lastConverged() const noexcept { return lastConverged_; }
    std::size_t lastNonFiniteCount() const noexcept { return lastNonFiniteCount_; }
    tweaker40::circuit::SolveStatus lastStatus() const noexcept { return solver_.lastStatus(); }
    std::size_t lastIterations() const noexcept { return solver_.lastIterationCount(); }
    const FxLoopControls& controls() const noexcept { return controls_; }

    double v3BPlusVolts() const noexcept { return solver_.nodeVoltage(kNodeV3BPlus); }
    double v3aGridVolts() const noexcept { return solver_.nodeVoltage(kNodeV3aG); }
    double v3aCathodeVolts() const noexcept { return solver_.nodeVoltage(kNodeV3aK); }
    double v3aTapVolts() const noexcept { return solver_.nodeVoltage(kNodeV3aKTap); }
    double v3bPlateVolts() const noexcept { return solver_.nodeVoltage(kNodeV3bP); }
    double v3bGridVolts() const noexcept { return solver_.nodeVoltage(kNodeV3bG); }
    double v3bCathodeVolts() const noexcept { return solver_.nodeVoltage(kNodeV3bK); }
    double sendJackVolts() const noexcept { return solver_.nodeVoltage(kNodeFxSendJack); }
    double returnInVolts() const noexcept { return solver_.nodeVoltage(kNodeFxRetIn); }
    double outputVolts() const noexcept { return solver_.nodeVoltage(kNodePiInFromFx); }

private:
    static constexpr std::size_t kInvalid = static_cast<std::size_t>(-1);
    static constexpr std::size_t kVoltageSourceCount = 3;

    static constexpr std::size_t kNodeBPlusPi = 1;
    static constexpr std::size_t kNodeV3BPlus = 2;
    static constexpr std::size_t kNodeBias18 = 3;
    static constexpr std::size_t kNodeFxIn = 4;
    static constexpr std::size_t kNodeFxMute = 5;
    static constexpr std::size_t kNodeV3aG = 6;
    static constexpr std::size_t kNodeV3aK = 7;
    static constexpr std::size_t kNodeV3aKTap = 8;
    static constexpr std::size_t kNodeFxSendRaw = 9;
    static constexpr std::size_t kNodeRl13R = 10;
    static constexpr std::size_t kNodeFxSendDiv = 11;
    static constexpr std::size_t kNodeSw1Lvl = 12;
    static constexpr std::size_t kNodeU2aInR1 = 13;
    static constexpr std::size_t kNodeU2aInp = 14;
    static constexpr std::size_t kNodeU2aOut = 15;
    static constexpr std::size_t kNodeU2aR4C1 = 16;
    static constexpr std::size_t kNodeFxSendJack = 17;
    static constexpr std::size_t kNodeFxRetJack = 18;
    static constexpr std::size_t kNodeFxRetIn = 19;
    static constexpr std::size_t kNodeU2bInR9 = 20;
    static constexpr std::size_t kNodeU2bInp = 21;
    static constexpr std::size_t kNodeU2bInn = 22;
    static constexpr std::size_t kNodeU2bR10C4 = 23;
    static constexpr std::size_t kNodeU2bOut = 24;
    static constexpr std::size_t kNodeU2bOutAc = 25;
    static constexpr std::size_t kNodeFxSum = 26;
    static constexpr std::size_t kNodeV3bG = 27;
    static constexpr std::size_t kNodeV3bK = 28;
    static constexpr std::size_t kNodeV3bP = 29;
    static constexpr std::size_t kNodeFxOutAtten = 30;
    static constexpr std::size_t kNodePiInFromFx = 31;
    static constexpr std::size_t kNodeCount = 31;

    static constexpr double switchOhms(bool closed) noexcept
    {
        return closed ? FxLoopSchematicValues::kSwitchClosedOhms : FxLoopSchematicValues::kSwitchOpenOhms;
    }

    static bool hasNonFiniteControl(const FxLoopControls& c) noexcept
    {
        return !std::isfinite(c.bPlusPiVolts) || !std::isfinite(c.opAmpBiasVolts);
    }

    static bool isValidControlRange(const FxLoopControls& c) noexcept
    {
        const bool validLevel = (c.level == FxLoopLevel::Instrument || c.level == FxLoopLevel::Line);
        return validLevel && c.bPlusPiVolts > 0.0 && c.opAmpBiasVolts > 0.0;
    }

    tweaker40::circuit::SolveStatus retrySteepNonlinearStep(double fxInVolts) noexcept
    {
        // Step-cap and dt-substep fallback crosses steep NE5532 saturation knees without Newton cycling.
        const auto saved = solver_.newtonConfig();
        auto tryStep = [&](double dtSec, double vStep, std::size_t minIters) noexcept {
            auto cfg = saved;
            cfg.maxVoltageStep = vStep;
            cfg.maxIterations = std::max(saved.maxIterations, minIters);
            solver_.setNewtonConfig(cfg);
            return solver_.stepTransient(dtSec);
        };

        const double dt = solver_.timeStepSeconds();
        auto status = tweaker40::circuit::SolveStatus::ConvergenceFailed;
        for (const double vStep : {0.5, 0.05, 0.005}) {
            status = tryStep(dt, vStep, 200);
            if (status == tweaker40::circuit::SolveStatus::Ok) {
                solver_.setNewtonConfig(saved);
                return status;
            }
        }

        constexpr int kSubSteps = 16;
        const double subDt = dt / static_cast<double>(kSubSteps);
        for (int k = 1; k <= kSubSteps; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(kSubSteps);
            solver_.setVoltageSourceValue(vInIdx_, prevInputVolts_ + frac * (fxInVolts - prevInputVolts_));
            status = tryStep(subDt, 0.5, 200);
            if (status == tweaker40::circuit::SolveStatus::ConvergenceFailed) {
                for (const double vStep : {0.05, 0.005, 0.001}) {
                    status = tryStep(subDt, vStep, 1000);
                    if (status == tweaker40::circuit::SolveStatus::Ok)
                        break;
                }
            }
            if (status != tweaker40::circuit::SolveStatus::Ok) {
                solver_.setNewtonConfig(saved);
                return status;
            }
        }

        solver_.setNewtonConfig(saved);
        return tweaker40::circuit::SolveStatus::Ok;
    }

    tweaker40::circuit::LinearMna solver_;
    tweaker40::circuit::devices::Triode12AX7Device v3a_;
    tweaker40::circuit::devices::Triode12AX7Device v3b_;
    tweaker40::circuit::devices::OpAmpNE5532Device u2a_;
    tweaker40::circuit::devices::OpAmpNE5532Device u2b_;
    FxLoopControls controls_{};
    double prevInputVolts_ = 0.0;
    std::size_t lastNonFiniteCount_ = 0;

    std::size_t vBPlusPiIdx_ = kInvalid;
    std::size_t vBias18Idx_ = kInvalid;
    std::size_t vInIdx_ = kInvalid;
    std::size_t rU3MuteIdx_ = kInvalid;
    std::size_t rRl1LeftIdx_ = kInvalid;
    std::size_t rRl1RightIdx_ = kInvalid;
    std::size_t rSw1LvlIdx_ = kInvalid;
    bool prepared_ = false;
    bool controlsApplied_ = false;
    bool lastConverged_ = false;
};

} // namespace tweaker40::amp
