#pragma once

#include "ToneStackValues.h"
#include "Circuit/Core/LinearMna.h"
#include "Circuit/Devices/OpAmpNE5532.h"
#include "Circuit/Devices/Triode12AX7.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tweaker40::amp {

// SW6 tone stack voicing selector (TWEAKER40-PRE PRE1 PCB).
enum class VoicingMode {
    USA = 0,
    AC = 1,
    BRIT = 2,
};

// Immutable component values transcribed from TWEAKER40-PRE (PRE1 PCB + PRE2 PCB).
// Note: PRE1 and PRE2 refdes namespaces restart per PCB (e.g., PRE1 R18=56k vs PRE2 R18=10k).
struct PreampSchematicValues : ToneStackValues {
    static constexpr double kNominalBPlusMainVolts = 325.0; // PRE1 B_PLUS_MAIN operating point
    static constexpr double kNominalPre2BiasVolts = 18.0;   // PRE2 CN5.2 mid-supply bias (36VDC / 2)

    // Supply & B+ decoupling (PRE1 D5-D7)
    static constexpr double kR43Ohms = 4700.0;
    static constexpr double kC44Farads = 10e-6;

    // CH1 passive input network & VR2 Gain (PRE1 D3-D4)
    static constexpr double kC2Farads = 1e-9;
    static constexpr double kC9Farads = 470e-12;
    static constexpr double kR12Ohms = 220e3;
    static constexpr double kVr2TotalOhms = 1e6;
    static constexpr double kR11Ohms = 10e6;
    static constexpr double kC12Farads = 150e-12;
    static constexpr double kR21Ohms = 4.7e6;

    // V1A stage & RL3 CLEAN/HOT switching (PRE1 V-1 pins 6/7/8)
    static constexpr double kR25Ohms = 10e3;
    static constexpr double kR24CleanOhms = 150e3;
    static constexpr double kR24HotOpenOhms = 1e12;
    static constexpr double kR31Ohms = 10e3;
    static constexpr double kR38Ohms = 2.7e3;
    static constexpr double kC30Farads = 0.68e-6;
    static constexpr double kR18CleanOhms = 56e3;
    static constexpr double kR45Ohms = 100e3;
    static constexpr double kC47Farads = 470e-12;

    // Inter-stage V1A -> V1B & RL2 CLEAN/HOT switching (PRE1 D6)
    static constexpr double kC45Farads = 0.022e-6;
    static constexpr double kR33Ohms = 470e3;
    static constexpr double kR26Ohms = 470e3;
    static constexpr double kC23Farads = 470e-12;
    static constexpr double kR27CleanOhms = 220e3;
    static constexpr double kR20HotOhms = 4.7e6;

    // V1B stage & tone stack coupling (PRE1 V-1 pins 1/2/3)
    static constexpr double kR40Ohms = 100e3;
    static constexpr double kC40Farads = 470e-12;
    static constexpr double kR28Ohms = 1.5e3;
    static constexpr double kC28Farads = 10e-6;
    static constexpr double kC34Farads = 0.1e-6;
    static constexpr double kR29Ohms = 4.7e6;

    // PRE2 PCB active Mid-Cut EQ (IC1A/IC1B NE5532N + RL1)
    static constexpr double kPre2R18Ohms = 10e3;
    static constexpr double kPre2C9Farads = 10e-6;
    static constexpr double kPre2R20Ohms = 10e3;
    static constexpr double kPre2R21Ohms = 470e3;
    static constexpr double kPre2R19Ohms = 100.0;
    static constexpr double kPre2C8Farads = 10e-6;
    static constexpr double kPre2R17Ohms = 220e3;
    static constexpr double kPre2R12Ohms = 220e3;
    static constexpr double kPre2R10Ohms = 220e3;
    static constexpr double kPre2C6Farads = 250e-12;
    static constexpr double kPre2C5Farads = 0.0047e-6;
    static constexpr double kPre2R15Ohms = 100e3;
    static constexpr double kPre2R9Ohms = 1e6;
    static constexpr double kPre2C4Farads = 10e-6;
    static constexpr double kPre2R16Ohms = 470e3;
    static constexpr double kPre2R13Ohms = 10e3;
    static constexpr double kPre2R11Ohms = 47e3;
    static constexpr double kPre2C3Farads = 22e-12;
    static constexpr double kPre2R7Ohms = 10e3;
    static constexpr double kPre2C1Farads = 10e-6;
    static constexpr double kPre2R8Ohms = 4.7e3;
    static constexpr double kPre2C2Farads = 10e-6;
    static constexpr double kPre2C7Farads = 0.027e-6;
    static constexpr double kPre2R14Ohms = 10e3;

    static constexpr double kSwitchClosedOhms = 1e-3;
    static constexpr double kSwitchOpenOhms = 1e12;
};

struct PreampControls {
    double gain = 0.5;                              // VR2 electrical wiper ratio in [0.0, 1.0]
    double master = 0.5;                            // VR7 electrical wiper ratio in [0.0, 1.0]
    double bass = 0.5;                              // VR3 electrical rheostat ratio in [0.0, 1.0]
    double mid = 0.5;                               // VR4 electrical rheostat ratio in [0.0, 1.0]
    double treble = 0.5;                            // VR5 electrical wiper ratio in [0.0, 1.0]
    bool tight = false;                             // SW5: true = TIGHT (C9 active), false = DEEP
    bool bright = false;                            // SW4: true = BRIGHT (R11 shorted), false = NORMAL
    bool deep = false;                              // Explicit DEEP override for SW5 (effectiveTight = tight && !deep)
    bool hot = false;                               // RL3 + RL2: false = CLEAN, true = HOT
    VoicingMode voicing = VoicingMode::USA;         // SW6: USA / AC / BRIT
    bool midCutEq = false;                          // PRE2 RL1: false = Bypass, true = Mid-Cut EQ active
    double bPlusMainVolts = PreampSchematicValues::kNominalBPlusMainVolts;
};

inline bool controlsEqual(const PreampControls& a, const PreampControls& b) noexcept
{
    return a.tight == b.tight &&
           a.bright == b.bright &&
           a.deep == b.deep &&
           a.hot == b.hot &&
           a.voicing == b.voicing &&
           a.midCutEq == b.midCutEq &&
           std::abs(a.gain - b.gain) <= 0.0 &&
           std::abs(a.master - b.master) <= 0.0 &&
           std::abs(a.bass - b.bass) <= 0.0 &&
           std::abs(a.mid - b.mid) <= 0.0 &&
           std::abs(a.treble - b.treble) <= 0.0 &&
           std::abs(a.bPlusMainVolts - b.bPlusMainVolts) <= 0.0;
}

// Full JUCE-free TWEAKER40-PRE preamp (CH1 input -> V1A -> RL3/RL2 -> V1B -> SW6 tone stack -> Master -> PRE2 EQ).
class PreampStage {
public:
    PreampStage() = default;
    PreampStage(const PreampStage&) = delete;
    PreampStage& operator=(const PreampStage&) = delete;
    PreampStage(PreampStage&&) = delete;
    PreampStage& operator=(PreampStage&&) = delete;

    tweaker40::circuit::SolveStatus prepare(
        double sampleRateHz,
        const PreampControls& controls = {},
        double loadOhms = PreampSchematicValues::kDefaultLoadOhms,
        tweaker40::circuit::IntegrationMethod method = tweaker40::circuit::IntegrationMethod::Trapezoidal,
        tweaker40::circuit::devices::Koren12AX7Params triodeParams = {},
        tweaker40::circuit::devices::OpAmpNE5532Params opAmpParams = {})
    {
        prepared_ = false;
        controlsApplied_ = false;
        if (!std::isfinite(sampleRateHz) || !std::isfinite(loadOhms) || hasNonFiniteControl(controls))
            return tweaker40::circuit::SolveStatus::NonFinite;
        if (sampleRateHz <= 0.0 || loadOhms <= 0.0 || !isValidControlRange(controls))
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        const double dt = 1.0 / sampleRateHz;
        solver_.resetTopology();

        // Voltage sources
        vBpIdx_ = solver_.addVoltageSource(kNodeBPlusMain, 0, controls.bPlusMainVolts);
        vInIdx_ = solver_.addVoltageSource(kNodeCh1In, 0, 0.0);
        vBias18Idx_ = solver_.addVoltageSource(kNodeBias18V, 0, PreampSchematicValues::kNominalPre2BiasVolts);

        // Shared B+ decoupling: B_PLUS_MAIN -> R43 -> B_PLUS_V1 (C44 to AGND)
        solver_.addResistor(kNodeBPlusMain, kNodeBPlusV1, PreampSchematicValues::kR43Ohms);
        solver_.addCapacitor(kNodeBPlusV1, 0, PreampSchematicValues::kC44Farads);

        // Input / CH1 passives -> V1A grid
        solver_.addCapacitor(kNodeCh1In, kNodeTightMid, PreampSchematicValues::kC2Farads);
        solver_.addCapacitor(kNodeTightMid, kNodeTightOut, PreampSchematicValues::kC9Farads);
        rSw5Idx_ = solver_.addResistor(kNodeTightMid, kNodeTightOut, PreampSchematicValues::kSwitchClosedOhms);
        solver_.addResistor(kNodeTightOut, kNodeBrightIn, PreampSchematicValues::kR12Ohms);

        solver_.addResistor(kNodeBrightIn, kNodeBrightSw, PreampSchematicValues::kR11Ohms);
        rSw4Idx_ = solver_.addResistor(kNodeBrightIn, kNodeBrightSw, PreampSchematicValues::kSwitchOpenOhms);
        solver_.addCapacitor(kNodeBrightSw, kNodeGainSelOut, PreampSchematicValues::kC12Farads);

        rVr2TopIdx_ = solver_.addResistor(kNodeBrightIn, kNodeGainSelOut, 0.5 * PreampSchematicValues::kVr2TotalOhms);
        rVr2BotIdx_ = solver_.addResistor(kNodeGainSelOut, 0, 0.5 * PreampSchematicValues::kVr2TotalOhms);
        solver_.addResistor(kNodeGainSelOut, 0, PreampSchematicValues::kR21Ohms);

        solver_.addResistor(kNodeGainSelOut, kNodeV1aGridMid, PreampSchematicValues::kR25Ohms);
        r24Idx_ = solver_.addResistor(kNodeV1aGridMid, 0, PreampSchematicValues::kR24CleanOhms);
        solver_.addResistor(kNodeV1aGridMid, kNodeV1aGrid, PreampSchematicValues::kR31Ohms);

        // V1A plate & cathode (RL3)
        solver_.addResistor(kNodeBPlusV1, kNodeV1aPlate, PreampSchematicValues::kR45Ohms);
        solver_.addCapacitor(kNodeBPlusV1, kNodeV1aPlate, PreampSchematicValues::kC47Farads);
        solver_.addResistor(kNodeV1aCathode, 0, PreampSchematicValues::kR38Ohms);
        solver_.addCapacitor(kNodeV1aCathode, kNodeV1aCathodeBypass, PreampSchematicValues::kC30Farads);
        r18V1aIdx_ = solver_.addResistor(kNodeV1aCathodeBypass, 0, PreampSchematicValues::kR18CleanOhms);

        // Inter-stage V1A -> V1B & RL2
        solver_.addCapacitor(kNodeV1aPlate, kNodeV1aToV1bCoupling, PreampSchematicValues::kC45Farads);
        solver_.addResistor(kNodeV1aToV1bCoupling, kNodeV1bGrid, PreampSchematicValues::kR33Ohms);
        solver_.addResistor(kNodeV1bGrid, 0, PreampSchematicValues::kR26Ohms);
        solver_.addCapacitor(kNodeV1bGrid, 0, PreampSchematicValues::kC23Farads);
        rRl2Idx_ = solver_.addResistor(kNodeV1bGrid, 0, PreampSchematicValues::kR27CleanOhms);

        // V1B plate & cathode -> Tone stack input
        solver_.addResistor(kNodeBPlusV1, kNodeV1bPlate, PreampSchematicValues::kR40Ohms);
        solver_.addCapacitor(kNodeBPlusV1, kNodeV1bPlate, PreampSchematicValues::kC40Farads);
        solver_.addResistor(kNodeV1bCathode, 0, PreampSchematicValues::kR28Ohms);
        solver_.addCapacitor(kNodeV1bCathode, 0, PreampSchematicValues::kC28Farads);
        solver_.addCapacitor(kNodeV1bPlate, kNodeTsIn, PreampSchematicValues::kC34Farads);
        solver_.addResistor(kNodeTsIn, 0, PreampSchematicValues::kR29Ohms);

        // Tone Stack + SW6 (USA/AC/BRIT)
        solver_.addResistor(kNodeTsIn, kNodeTsSlopeMid, PreampSchematicValues::kR10Ohms);
        rSw6R10Idx_ = solver_.addResistor(kNodeTsIn, kNodeTsSlopeMid, PreampSchematicValues::kSwitchOpenOhms);
        solver_.addResistor(kNodeTsSlopeMid, kNodeTsLowNode, PreampSchematicValues::kR2Ohms);

        solver_.addCapacitor(kNodeTsIn, kNodeTsTrebleMid, PreampSchematicValues::kC10Farads);
        solver_.addCapacitor(kNodeTsTrebleMid, kNodeTsTrebleOut, PreampSchematicValues::kC5Farads);
        rSw6C5Idx_ = solver_.addResistor(kNodeTsTrebleMid, kNodeTsTrebleOut, PreampSchematicValues::kSwitchOpenOhms);
        solver_.addCapacitor(kNodeTsTrebleMid, kNodeTsC11Top, PreampSchematicValues::kC11Farads);
        solver_.addResistor(kNodeTsC11Top, kNodeTsTrebleOut, PreampSchematicValues::kR9Ohms);
        rSw6C11Idx_ = solver_.addResistor(kNodeTsC11Top, kNodeTsTrebleOut, PreampSchematicValues::kSwitchClosedOhms);

        solver_.addCapacitor(kNodeTsLowNode, kNodeTsBassTop, PreampSchematicValues::kC3Farads);
        solver_.addCapacitor(kNodeTsLowNode, kNodeTsMidTop, PreampSchematicValues::kC4Farads);

        rVr5TopIdx_ = solver_.addResistor(kNodeTsTrebleOut, kNodeTsOut, 0.5 * PreampSchematicValues::kVr5TrebleTotalOhms);
        rVr5BotIdx_ = solver_.addResistor(kNodeTsOut, kNodeTsBassTop, 0.5 * PreampSchematicValues::kVr5TrebleTotalOhms);
        rVr3Idx_ = solver_.addResistor(kNodeTsBassTop, kNodeTsMidTop, 0.5 * PreampSchematicValues::kVr3BassTotalOhms);
        rVr4Idx_ = solver_.addResistor(kNodeTsMidTop, 0, 0.5 * PreampSchematicValues::kVr4MidTotalOhms);

        // Master volume (VR7 + R3)
        rVr7TopIdx_ = solver_.addResistor(kNodeTsOut, kNodeMasterOut, 0.5 * PreampSchematicValues::kVr7MasterTotalOhms);
        rVr7BotIdx_ = solver_.addResistor(kNodeMasterOut, 0, 0.5 * PreampSchematicValues::kVr7MasterTotalOhms);
        solver_.addResistor(kNodeMasterOut, 0, PreampSchematicValues::kR3Ohms);

        // PRE2 RL1 routing (Bypass vs Active Mid-Cut EQ)
        rRl1BypassIdx_ = solver_.addResistor(kNodeMasterOut, kNodeOut, PreampSchematicValues::kSwitchClosedOhms);
        rRl1EqInIdx_ = solver_.addResistor(kNodeMasterOut, kNodePre2EqIn, PreampSchematicValues::kSwitchOpenOhms);
        rRl1EqInGndIdx_ = solver_.addResistor(kNodePre2EqIn, 0, PreampSchematicValues::kSwitchClosedOhms);
        rRl1EqOutIdx_ = solver_.addResistor(kNodePre2EqOut, kNodeOut, PreampSchematicValues::kSwitchOpenOhms);
        solver_.addResistor(kNodeOut, 0, loadOhms);

        // PRE2 IC1A follower + bridged-T notch + IC1B gain stage
        solver_.addResistor(kNodePre2EqIn, kNodePre2C9Left, PreampSchematicValues::kPre2R18Ohms);
        solver_.addCapacitor(kNodePre2C9Left, kNodePre2C9Right, PreampSchematicValues::kPre2C9Farads);
        solver_.addResistor(kNodePre2C9Right, kNodeBias18V, PreampSchematicValues::kPre2R21Ohms);
        solver_.addResistor(kNodePre2C9Right, kNodeIc1aPos, PreampSchematicValues::kPre2R20Ohms);

        solver_.addResistor(kNodeIc1aOut, kNodePre2R19Right, PreampSchematicValues::kPre2R19Ohms);
        solver_.addCapacitor(kNodePre2R19Right, kNodePre2NotchIn, PreampSchematicValues::kPre2C8Farads);
        solver_.addResistor(kNodePre2NotchIn, 0, PreampSchematicValues::kPre2R17Ohms);
        solver_.addResistor(kNodePre2NotchIn, kNodePre2NotchMid, PreampSchematicValues::kPre2R12Ohms);
        solver_.addResistor(kNodePre2NotchMid, kNodePre2NotchOut, PreampSchematicValues::kPre2R10Ohms);
        solver_.addCapacitor(kNodePre2NotchIn, kNodePre2NotchOut, PreampSchematicValues::kPre2C6Farads);
        solver_.addCapacitor(kNodePre2NotchMid, kNodePre2C5Bot, PreampSchematicValues::kPre2C5Farads);
        solver_.addResistor(kNodePre2C5Bot, 0, PreampSchematicValues::kPre2R15Ohms);
        solver_.addResistor(kNodePre2NotchOut, 0, PreampSchematicValues::kPre2R9Ohms);

        solver_.addCapacitor(kNodePre2NotchOut, kNodePre2C4Right, PreampSchematicValues::kPre2C4Farads);
        solver_.addResistor(kNodePre2C4Right, kNodeBias18V, PreampSchematicValues::kPre2R16Ohms);
        solver_.addResistor(kNodePre2C4Right, kNodeIc1bPos, PreampSchematicValues::kPre2R13Ohms);

        solver_.addResistor(kNodeIc1bNeg, kNodeIc1bOut, PreampSchematicValues::kPre2R11Ohms);
        solver_.addCapacitor(kNodeIc1bNeg, kNodeIc1bOut, PreampSchematicValues::kPre2C3Farads);
        solver_.addResistor(kNodeIc1bNeg, kNodePre2C1Top, PreampSchematicValues::kPre2R7Ohms);
        solver_.addCapacitor(kNodePre2C1Top, 0, PreampSchematicValues::kPre2C1Farads);

        solver_.addResistor(kNodeIc1bOut, kNodePre2R8Right, PreampSchematicValues::kPre2R8Ohms);
        solver_.addCapacitor(kNodePre2R8Right, kNodePre2EqOut, PreampSchematicValues::kPre2C2Farads);
        solver_.addCapacitor(kNodePre2EqOut, 0, PreampSchematicValues::kPre2C7Farads);
        solver_.addResistor(kNodePre2EqOut, 0, PreampSchematicValues::kPre2R14Ohms);

        constexpr std::size_t dim = kNodeCount + kVoltageSourceCount;
        if (!v1a_.bind(kNodeV1aPlate - 1, kNodeV1aGrid - 1, kNodeV1aCathode - 1, dim, triodeParams) ||
            !v1b_.bind(kNodeV1bPlate - 1, kNodeV1bGrid - 1, kNodeV1bCathode - 1, dim, triodeParams) ||
            !ic1a_.bind(kNodeIc1aPos - 1, kNodeIc1aOut - 1, kNodeIc1aOut - 1, kNodeBias18V - 1, dim, opAmpParams) ||
            !ic1b_.bind(kNodeIc1bPos - 1, kNodeIc1bNeg - 1, kNodeIc1bOut - 1, kNodeBias18V - 1, dim, opAmpParams)) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        solver_.addNonlinearStamp(v1a_.stamp());
        solver_.addNonlinearStamp(v1b_.stamp());
        solver_.addNonlinearStamp(ic1a_.stamp());
        solver_.addNonlinearStamp(ic1b_.stamp());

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
        if (!prepared_)
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        if (!solver_.setVoltageSourceValue(vBpIdx_, controls_.bPlusMainVolts) ||
            !solver_.setVoltageSourceValue(vInIdx_, 0.0) ||
            !solver_.setVoltageSourceValue(vBias18Idx_, PreampSchematicValues::kNominalPre2BiasVolts)) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        const auto savedCfg = solver_.newtonConfig();
        auto dcCfg = savedCfg;
        dcCfg.maxIterations = std::max<std::size_t>(savedCfg.maxIterations, 250);
        dcCfg.maxVoltageStep = std::max(savedCfg.maxVoltageStep, 25.0);
        solver_.setNewtonConfig(dcCfg);
        const auto status = solver_.solveDc();
        solver_.setNewtonConfig(savedCfg);
        return status;
    }

    void resetState() noexcept
    {
        solver_.resetState();
        prevInputVolts_ = 0.0;
    }

    bool setControls(const PreampControls& controls) noexcept
    {
        if (!prepared_ || hasNonFiniteControl(controls) || !isValidControlRange(controls))
            return false;
        if (controlsApplied_ && controlsEqual(controls_, controls))
            return true;

        const bool effectiveTight = controls.tight && !controls.deep;
        const auto gainLegs = potLegs(controls.gain, PreampSchematicValues::kVr2TotalOhms);
        const auto trebleLegs = potLegs(controls.treble, PreampSchematicValues::kVr5TrebleTotalOhms);
        const auto masterLegs = potLegs(controls.master, PreampSchematicValues::kVr7MasterTotalOhms);

        const bool ok =
            solver_.setVoltageSourceValue(vBpIdx_, controls.bPlusMainVolts) &&
            solver_.setResistorValue(rSw5Idx_, switchOhms(!effectiveTight)) &&
            solver_.setResistorValue(rSw4Idx_, switchOhms(controls.bright)) &&
            solver_.setResistorValue(rVr2TopIdx_, gainLegs.topOhms) &&
            solver_.setResistorValue(rVr2BotIdx_, gainLegs.botOhms) &&
            solver_.setResistorValue(
                r18V1aIdx_,
                controls.hot ? PreampSchematicValues::kSwitchClosedOhms : PreampSchematicValues::kR18CleanOhms) &&
            solver_.setResistorValue(
                r24Idx_,
                controls.hot ? PreampSchematicValues::kR24HotOpenOhms : PreampSchematicValues::kR24CleanOhms) &&
            solver_.setResistorValue(
                rRl2Idx_,
                controls.hot ? PreampSchematicValues::kR20HotOhms : PreampSchematicValues::kR27CleanOhms) &&
            solver_.setResistorValue(rSw6R10Idx_, switchOhms(controls.voicing == VoicingMode::BRIT)) &&
            solver_.setResistorValue(rSw6C5Idx_, switchOhms(controls.voicing == VoicingMode::BRIT)) &&
            solver_.setResistorValue(rSw6C11Idx_, switchOhms(controls.voicing == VoicingMode::USA)) &&
            solver_.setResistorValue(rVr5TopIdx_, trebleLegs.topOhms) &&
            solver_.setResistorValue(rVr5BotIdx_, trebleLegs.botOhms) &&
            solver_.setResistorValue(rVr3Idx_, rheostatOhms(controls.bass, PreampSchematicValues::kVr3BassTotalOhms)) &&
            solver_.setResistorValue(rVr4Idx_, rheostatOhms(controls.mid, PreampSchematicValues::kVr4MidTotalOhms)) &&
            solver_.setResistorValue(rVr7TopIdx_, masterLegs.topOhms) &&
            solver_.setResistorValue(rVr7BotIdx_, masterLegs.botOhms) &&
            solver_.setResistorValue(rRl1BypassIdx_, switchOhms(!controls.midCutEq)) &&
            solver_.setResistorValue(rRl1EqInIdx_, switchOhms(controls.midCutEq)) &&
            solver_.setResistorValue(rRl1EqInGndIdx_, switchOhms(!controls.midCutEq)) &&
            solver_.setResistorValue(rRl1EqOutIdx_, switchOhms(controls.midCutEq));

        if (ok) {
            controls_ = controls;
            controlsApplied_ = true;
        }
        return ok;
    }

    tweaker40::circuit::SolveStatus processSample(double inputVolts, double& outputVolts) noexcept
    {
        if (!prepared_) {
            outputVolts = 0.0;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        if (!std::isfinite(inputVolts)) {
            outputVolts = outputVoltage();
            return tweaker40::circuit::SolveStatus::NonFinite;
        }

        solver_.setVoltageSourceValue(vInIdx_, inputVolts);
        auto status = solver_.stepTransient();
        if (status == tweaker40::circuit::SolveStatus::ConvergenceFailed)
            status = retrySteepNonlinearStep(inputVolts);
        if (status == tweaker40::circuit::SolveStatus::Ok)
            prevInputVolts_ = inputVolts;
        const double vOut = outputVoltage();
        outputVolts = std::isfinite(vOut) ? vOut : 0.0;
        return status;
    }

    bool isPrepared() const noexcept { return prepared_; }
    bool isWoodburyActive() const noexcept { return solver_.isWoodburyActive(); }
    tweaker40::circuit::SolveStatus lastStatus() const noexcept { return solver_.lastStatus(); }
    std::size_t lastIterations() const noexcept { return solver_.lastIterationCount(); }
    const PreampControls& controls() const noexcept { return controls_; }

    double bPlusV1Voltage() const noexcept { return solver_.nodeVoltage(kNodeBPlusV1); }
    double v1aPlateVoltage() const noexcept { return solver_.nodeVoltage(kNodeV1aPlate); }
    double v1aCathodeVoltage() const noexcept { return solver_.nodeVoltage(kNodeV1aCathode); }
    double v1aGridVoltage() const noexcept { return solver_.nodeVoltage(kNodeV1aGrid); }
    double v1bPlateVoltage() const noexcept { return solver_.nodeVoltage(kNodeV1bPlate); }
    double v1bCathodeVoltage() const noexcept { return solver_.nodeVoltage(kNodeV1bCathode); }
    double v1bGridVoltage() const noexcept { return solver_.nodeVoltage(kNodeV1bGrid); }
    double toneStackOutVoltage() const noexcept { return solver_.nodeVoltage(kNodeTsOut); }
    double masterOutVoltage() const noexcept { return solver_.nodeVoltage(kNodeMasterOut); }
    double ic1aOutputVoltage() const noexcept { return solver_.nodeVoltage(kNodeIc1aOut); }
    double ic1bOutputVoltage() const noexcept { return solver_.nodeVoltage(kNodeIc1bOut); }
    double outputVoltage() const noexcept { return solver_.nodeVoltage(kNodeOut); }

private:
    static constexpr std::size_t kInvalid = static_cast<std::size_t>(-1);
    static constexpr std::size_t kVoltageSourceCount = 3;

    static constexpr std::size_t kNodeBPlusMain = 1;
    static constexpr std::size_t kNodeBPlusV1 = 2;
    static constexpr std::size_t kNodeCh1In = 3;
    static constexpr std::size_t kNodeTightMid = 4;
    static constexpr std::size_t kNodeTightOut = 5;
    static constexpr std::size_t kNodeBrightIn = 6;
    static constexpr std::size_t kNodeBrightSw = 7;
    static constexpr std::size_t kNodeGainSelOut = 8;
    static constexpr std::size_t kNodeV1aGridMid = 9;
    static constexpr std::size_t kNodeV1aGrid = 10;
    static constexpr std::size_t kNodeV1aPlate = 11;
    static constexpr std::size_t kNodeV1aCathode = 12;
    static constexpr std::size_t kNodeV1aCathodeBypass = 13;
    static constexpr std::size_t kNodeV1aToV1bCoupling = 14;
    static constexpr std::size_t kNodeV1bGrid = 15;
    static constexpr std::size_t kNodeV1bPlate = 16;
    static constexpr std::size_t kNodeV1bCathode = 17;
    static constexpr std::size_t kNodeTsIn = 18;
    static constexpr std::size_t kNodeTsSlopeMid = 19;
    static constexpr std::size_t kNodeTsLowNode = 20;
    static constexpr std::size_t kNodeTsTrebleMid = 21;
    static constexpr std::size_t kNodeTsC11Top = 22;
    static constexpr std::size_t kNodeTsTrebleOut = 23;
    static constexpr std::size_t kNodeTsOut = 24;
    static constexpr std::size_t kNodeTsBassTop = 25;
    static constexpr std::size_t kNodeTsMidTop = 26;
    static constexpr std::size_t kNodeMasterOut = 27;
    static constexpr std::size_t kNodeBias18V = 28;
    static constexpr std::size_t kNodePre2EqIn = 29;
    static constexpr std::size_t kNodePre2C9Left = 30;
    static constexpr std::size_t kNodePre2C9Right = 31;
    static constexpr std::size_t kNodeIc1aPos = 32;
    static constexpr std::size_t kNodeIc1aOut = 33;
    static constexpr std::size_t kNodePre2R19Right = 34;
    static constexpr std::size_t kNodePre2NotchIn = 35;
    static constexpr std::size_t kNodePre2NotchMid = 36;
    static constexpr std::size_t kNodePre2C5Bot = 37;
    static constexpr std::size_t kNodePre2NotchOut = 38;
    static constexpr std::size_t kNodePre2C4Right = 39;
    static constexpr std::size_t kNodeIc1bPos = 40;
    static constexpr std::size_t kNodeIc1bNeg = 41;
    static constexpr std::size_t kNodePre2C1Top = 42;
    static constexpr std::size_t kNodeIc1bOut = 43;
    static constexpr std::size_t kNodePre2R8Right = 44;
    static constexpr std::size_t kNodePre2EqOut = 45;
    static constexpr std::size_t kNodeOut = 46;
    static constexpr std::size_t kNodeCount = 46;

    struct PotLegs {
        double topOhms;
        double botOhms;
    };

    static constexpr double switchOhms(bool closed) noexcept
    {
        return closed ? PreampSchematicValues::kSwitchClosedOhms : PreampSchematicValues::kSwitchOpenOhms;
    }

    static PotLegs potLegs(double wiper, double totalOhms) noexcept
    {
        return {
            std::max(PreampSchematicValues::kPotMinLegOhms, (1.0 - wiper) * totalOhms),
            std::max(PreampSchematicValues::kPotMinLegOhms, wiper * totalOhms),
        };
    }

    static double rheostatOhms(double ratio, double totalOhms) noexcept
    {
        return std::max(PreampSchematicValues::kPotMinLegOhms, ratio * totalOhms);
    }

    static bool hasNonFiniteControl(const PreampControls& c) noexcept
    {
        return !std::isfinite(c.gain) || !std::isfinite(c.master) || !std::isfinite(c.bass) ||
               !std::isfinite(c.mid) || !std::isfinite(c.treble) || !std::isfinite(c.bPlusMainVolts);
    }

    static bool isValidControlRange(const PreampControls& c) noexcept
    {
        const bool validVoicing =
            c.voicing == VoicingMode::USA || c.voicing == VoicingMode::AC || c.voicing == VoicingMode::BRIT;
        return validVoicing && c.bPlusMainVolts > 0.0 &&
               c.gain >= 0.0 && c.gain <= 1.0 &&
               c.master >= 0.0 && c.master <= 1.0 &&
               c.bass >= 0.0 && c.bass <= 1.0 &&
               c.mid >= 0.0 && c.mid <= 1.0 &&
               c.treble >= 0.0 && c.treble <= 1.0;
    }

    tweaker40::circuit::SolveStatus retrySteepNonlinearStep(double inputVolts) noexcept
    {
        // Step-cap and dt-substep fallback crosses steep op-amp saturation knees without Newton cycling.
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
            solver_.setVoltageSourceValue(vInIdx_, prevInputVolts_ + frac * (inputVolts - prevInputVolts_));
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
    tweaker40::circuit::devices::Triode12AX7Device v1a_;
    tweaker40::circuit::devices::Triode12AX7Device v1b_;
    tweaker40::circuit::devices::OpAmpNE5532Device ic1a_;
    tweaker40::circuit::devices::OpAmpNE5532Device ic1b_;
    PreampControls controls_{};
    double prevInputVolts_ = 0.0;

    std::size_t vBpIdx_ = kInvalid;
    std::size_t vInIdx_ = kInvalid;
    std::size_t vBias18Idx_ = kInvalid;
    std::size_t rSw5Idx_ = kInvalid;
    std::size_t rSw4Idx_ = kInvalid;
    std::size_t rVr2TopIdx_ = kInvalid;
    std::size_t rVr2BotIdx_ = kInvalid;
    std::size_t r18V1aIdx_ = kInvalid;
    std::size_t r24Idx_ = kInvalid;
    std::size_t rRl2Idx_ = kInvalid;
    std::size_t rSw6R10Idx_ = kInvalid;
    std::size_t rSw6C5Idx_ = kInvalid;
    std::size_t rSw6C11Idx_ = kInvalid;
    std::size_t rVr5TopIdx_ = kInvalid;
    std::size_t rVr5BotIdx_ = kInvalid;
    std::size_t rVr3Idx_ = kInvalid;
    std::size_t rVr4Idx_ = kInvalid;
    std::size_t rVr7TopIdx_ = kInvalid;
    std::size_t rVr7BotIdx_ = kInvalid;
    std::size_t rRl1BypassIdx_ = kInvalid;
    std::size_t rRl1EqInIdx_ = kInvalid;
    std::size_t rRl1EqInGndIdx_ = kInvalid;
    std::size_t rRl1EqOutIdx_ = kInvalid;
    bool prepared_ = false;
    bool controlsApplied_ = false;
};

} // namespace tweaker40::amp
