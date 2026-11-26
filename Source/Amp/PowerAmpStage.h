#pragma once

#include "Circuit/Core/LinearMna.h"
#include "Circuit/Devices/Pentode6L6.h"
#include "Circuit/Devices/Triode12AX7.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

namespace tweaker40::amp {

// POWER PCB RL2 Vintage / Modern global NFB voicing switch.
enum class PowerMode {
    Vintage = 0,
    Modern = 1,
};

// IMP PCB SW1 speaker impedance tap selector.
enum class ImpedanceTap {
    Ohms4 = 0,
    Ohms8 = 1,
    Ohms16 = 2,
};

// Immutable component values transcribed from TWEAKER40-POWER (2/2, 2011.05.20)
// and TWEAKER40-PRE HV B+ chain (1/2, 2011.05.20), matching CircuitData/power_amp_v1.json.
struct PowerAmpSchematicValues {
    // 3-node B+ sag filter chain (TWEAKER40-PRE PRE1 PCB, grid B2-B3)
    static constexpr double kC29Farads = 100e-6;
    static constexpr double kR37Pre1Ohms = 470e3;
    // PRE1 R41 is printed "470K 5W" on TWEAKER40-PRE; resolved to 470.0 Ohm per anomaly_resolutions.PRE1_R41_value.
    static constexpr double kR41Pre1Ohms = 470.0;
    static constexpr double kC32Farads = 100e-6;
    static constexpr double kR44Pre1Ohms = 4.7e3;
    static constexpr double kC37Farads = 100e-6;

    // V-4 12AX7 Long-Tailed Pair Phase Inverter (TWEAKER40-POWER POWER PCB, grid C4-D5)
    static constexpr double kC39Farads = 0.01e-6;
    static constexpr double kR21Ohms = 82e3;
    static constexpr double kR22Ohms = 100e3;
    static constexpr double kC24Farads = 100e-12;
    static constexpr double kR38Ohms = 470.0;
    static constexpr double kR50Ohms = 1e6;
    static constexpr double kR31Ohms = 1e6;
    static constexpr double kR53Ohms = 10e3;
    static constexpr double kR52Ohms = 4.7e3;
    static constexpr double kC41Farads = 0.1e-6;

    // PI -> 6L6 coupling, bias feed, and grid stoppers (POWER PCB, grid C5-D5)
    static constexpr double kC31Farads = 0.022e-6;
    static constexpr double kR55Ohms = 220e3;
    static constexpr double kR35Ohms = 4.7e3;
    static constexpr double kC20Farads = 0.022e-6;
    static constexpr double kR56Ohms = 220e3;
    static constexpr double kR44PwrOhms = 4.7e3;

    // V-1 & V-2 6L6GC push-pull screen & cathode sense (POWER PCB, grid C6-D6)
    static constexpr double kR46Ohms = 1e3;
    static constexpr double kR45Ohms = 1e3;
    // F1 (F500mAL/250V) treated as 0 Ohm in series with R12 (1.0 Ohm 2W flameproof).
    static constexpr double kR12Ohms = 1.0;

    // Global NFB & POWER RL2 network (POWER PCB, grid B4-C5)
    static constexpr double kR25Ohms = 1e6;
    static constexpr double kC22Farads = 0.0068e-6;
    static constexpr double kR26Ohms = 100e3;
    static constexpr double kC23Farads = 1000e-12;
    static constexpr double kR42Ohms = 47e3;
    static constexpr double kC43Farads = 100e-6;
    static constexpr double kC42Farads = 0.1e-6;
    static constexpr double kR41PwrOhms = 2.7e3;
    static constexpr double kR34PwrOhms = 47e3;

    static constexpr double kSwitchClosedOhms = 1e-3;
    static constexpr double kSwitchOpenOhms = 1e12;
};

// Tunable / unprinted power-amp and transformer parameters kept separate from immutable schematic values.
struct PowerAmpUncertainDefaults {
    static constexpr double kHvRawVolts = 445.0;                  // Nominal post-standby HV rail before R_SAG
    static constexpr double kBiasVolts = -43.0;                   // Nominal VR1 B50K negative grid bias center
    static constexpr double kSagResistanceOhms = 50.0;            // Lumped PT HV DCR + rectifier/standby sag
    static constexpr double kPrimaryResistanceOhms = 70.0;        // Unprinted OT half-primary DCR (R_PRI1/R_PRI2)
    static constexpr double kPrimaryInductanceHenries = 15.0;     // Unprinted OT half-primary inductance (L_PRI1/L_PRI2)
    static constexpr double kCoreResistanceOhms = 100e3;          // Unprinted OT core loss across W_V1-W_V2
    static constexpr double kSecondaryResistanceOhms = 0.4;       // Unprinted OT secondary DCR (R_SEC)
    static constexpr double kOtPlateToPlateImpedanceOhms = 4000.0;// Unprinted OT Z_aa determining turns ratio 2n=sqrt(Z_aa/Z_tap)
    static constexpr double kDefaultSpeakerOhms = 8.0;            // Default speaker load across SPK_OUT-AGND
    static constexpr double kCouplerSeriesOhms = 0.002;           // Norton 3-winding VCCS coupler r_c (R_SEC_C = r_c/2)
};

// Controls and tunable operating-point / OT parameters for PowerAmpStage.
// Note: primaryInductanceHenries sets MNA inductor topology at prepare() and cannot be changed via setControls().
struct PowerAmpControls {
    PowerMode mode = PowerMode::Vintage;
    ImpedanceTap impedanceTap = ImpedanceTap::Ohms8;
    double speakerOhms = PowerAmpUncertainDefaults::kDefaultSpeakerOhms;
    double hvRawVolts = PowerAmpUncertainDefaults::kHvRawVolts;
    double biasVolts = PowerAmpUncertainDefaults::kBiasVolts;
    double sagResistanceOhms = PowerAmpUncertainDefaults::kSagResistanceOhms;
    double primaryInductanceHenries = PowerAmpUncertainDefaults::kPrimaryInductanceHenries;
    double primaryResistanceOhms = PowerAmpUncertainDefaults::kPrimaryResistanceOhms;
    double coreResistanceOhms = PowerAmpUncertainDefaults::kCoreResistanceOhms;
    double secondaryResistanceOhms = PowerAmpUncertainDefaults::kSecondaryResistanceOhms;
    double otPlateToPlateImpedanceOhms = PowerAmpUncertainDefaults::kOtPlateToPlateImpedanceOhms;
};

inline bool controlsEqual(const PowerAmpControls& a, const PowerAmpControls& b) noexcept
{
    return a.mode == b.mode &&
           a.impedanceTap == b.impedanceTap &&
           std::abs(a.speakerOhms - b.speakerOhms) <= 0.0 &&
           std::abs(a.hvRawVolts - b.hvRawVolts) <= 0.0 &&
           std::abs(a.biasVolts - b.biasVolts) <= 0.0 &&
           std::abs(a.sagResistanceOhms - b.sagResistanceOhms) <= 0.0 &&
           std::abs(a.primaryInductanceHenries - b.primaryInductanceHenries) <= 0.0 &&
           std::abs(a.primaryResistanceOhms - b.primaryResistanceOhms) <= 0.0 &&
           std::abs(a.coreResistanceOhms - b.coreResistanceOhms) <= 0.0 &&
           std::abs(a.secondaryResistanceOhms - b.secondaryResistanceOhms) <= 0.0 &&
           std::abs(a.otPlateToPlateImpedanceOhms - b.otPlateToPlateImpedanceOhms) <= 0.0;
}

// JUCE-free C++20 TWEAKER40-POWER stage (3-node B+ sag + V-4 12AX7 LTP PI + V-1/V-2 6L6GC push-pull + OT + NFB/RL2).
// Note: In the 1-secondary VCCS OT model, NFB_FB_IN shares the active SPK_OUT tap (matching 8R hardware FB.1->8R).
class PowerAmpStage {
public:
    PowerAmpStage() = default;
    PowerAmpStage(const PowerAmpStage&) = delete;
    PowerAmpStage& operator=(const PowerAmpStage&) = delete;
    PowerAmpStage(PowerAmpStage&&) = delete;
    PowerAmpStage& operator=(PowerAmpStage&&) = delete;

    tweaker40::circuit::SolveStatus prepare(
        double sampleRateHz,
        const PowerAmpControls& controls = {},
        tweaker40::circuit::IntegrationMethod method = tweaker40::circuit::IntegrationMethod::Trapezoidal,
        tweaker40::circuit::devices::Koren12AX7Params triodeParams = {},
        tweaker40::circuit::devices::Koren6L6Params pentodeParams = {})
    {
        prepared_ = false;
        controlsApplied_ = false;
        lastConverged_ = false;
        lastNonFiniteCount_ = 0;

        if (!std::isfinite(sampleRateHz) || hasNonFiniteControl(controls))
            return tweaker40::circuit::SolveStatus::NonFinite;
        if (sampleRateHz <= 0.0 || !isValidControlRange(controls))
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        const double dt = 1.0 / sampleRateHz;
        solver_.resetTopology();

        // Voltage sources
        vHvRawIdx_ = solver_.addVoltageSource(kNodeHvRaw, 0, controls.hvRawVolts);
        vBiasIdx_ = solver_.addVoltageSource(kNodeVBias, 0, controls.biasVolts);
        vInIdx_ = solver_.addVoltageSource(kNodePiIn, 0, 0.0);

        // 3-node B+ sag chain (PRE1 PCB)
        rSagIdx_ = solver_.addResistor(kNodeHvRaw, kNodeBPlusOtCt, controls.sagResistanceOhms);
        solver_.addCapacitor(kNodeBPlusOtCt, 0, PowerAmpSchematicValues::kC29Farads);
        solver_.addResistor(kNodeBPlusOtCt, 0, PowerAmpSchematicValues::kR37Pre1Ohms);
        solver_.addResistor(kNodeBPlusOtCt, kNodeBPlusScreen, PowerAmpSchematicValues::kR41Pre1Ohms);
        solver_.addCapacitor(kNodeBPlusScreen, 0, PowerAmpSchematicValues::kC32Farads);
        solver_.addResistor(kNodeBPlusScreen, kNodeBPlusPi, PowerAmpSchematicValues::kR44Pre1Ohms);
        solver_.addCapacitor(kNodeBPlusPi, 0, PowerAmpSchematicValues::kC37Farads);

        // V-4 12AX7 Long-Tailed Pair Phase Inverter (POWER PCB)
        solver_.addCapacitor(kNodePiIn, kNodeV4aG, PowerAmpSchematicValues::kC39Farads);
        solver_.addResistor(kNodeBPlusPi, kNodeV4aP, PowerAmpSchematicValues::kR21Ohms);
        solver_.addResistor(kNodeBPlusPi, kNodeV4bP, PowerAmpSchematicValues::kR22Ohms);
        solver_.addCapacitor(kNodeV4aP, kNodeV4bP, PowerAmpSchematicValues::kC24Farads);
        solver_.addResistor(kNodePiK, kNodePiTail, PowerAmpSchematicValues::kR38Ohms);
        solver_.addResistor(kNodeV4aG, kNodePiTail, PowerAmpSchematicValues::kR50Ohms);
        solver_.addResistor(kNodeV4bG, kNodePiTail, PowerAmpSchematicValues::kR31Ohms);
        solver_.addResistor(kNodePiTail, kNodePiNfb, PowerAmpSchematicValues::kR53Ohms);
        solver_.addResistor(kNodePiNfb, 0, PowerAmpSchematicValues::kR52Ohms);
        solver_.addCapacitor(kNodeV4bG, kNodePiNfb, PowerAmpSchematicValues::kC41Farads);

        // PI -> 6L6 coupling, bias feed & grid stoppers (POWER PCB)
        solver_.addCapacitor(kNodeV4aP, kNodeV2G1Pre, PowerAmpSchematicValues::kC31Farads);
        solver_.addResistor(kNodeV2G1Pre, kNodeVBias, PowerAmpSchematicValues::kR55Ohms);
        solver_.addResistor(kNodeV2G1Pre, kNodeV2G1, PowerAmpSchematicValues::kR35Ohms);
        solver_.addCapacitor(kNodeV4bP, kNodeV1G1Pre, PowerAmpSchematicValues::kC20Farads);
        solver_.addResistor(kNodeV1G1Pre, kNodeVBias, PowerAmpSchematicValues::kR56Ohms);
        solver_.addResistor(kNodeV1G1Pre, kNodeV1G1, PowerAmpSchematicValues::kR44PwrOhms);

        // V-1 & V-2 6L6GC push-pull screen & shared cathode sense (POWER PCB)
        solver_.addResistor(kNodeBPlusScreen, kNodeV1G2, PowerAmpSchematicValues::kR46Ohms);
        solver_.addResistor(kNodeBPlusScreen, kNodeV2G2, PowerAmpSchematicValues::kR45Ohms);
        solver_.addResistor(kNodePaK, 0, PowerAmpSchematicValues::kR12Ohms);

        // Output Transformer (IMP PCB) with 3-winding VCCS Norton coupler: V_sec_ideal = -V(W_V1, W_V2) / (2n)
        rPri1Idx_ = solver_.addResistor(kNodeV1P, kNodeWV1, controls.primaryResistanceOhms);
        rPri2Idx_ = solver_.addResistor(kNodeV2P, kNodeWV2, controls.primaryResistanceOhms);
        solver_.addInductor(kNodeWV1, kNodeBPlusOtCt, controls.primaryInductanceHenries);
        solver_.addInductor(kNodeWV2, kNodeBPlusOtCt, controls.primaryInductanceHenries);
        rCoreIdx_ = solver_.addResistor(kNodeWV1, kNodeWV2, controls.coreResistanceOhms);

        const double n = halfPrimaryTurnsRatio(controls);
        const double rc = PowerAmpUncertainDefaults::kCouplerSeriesOhms;
        const double gmSelf = 1.0 / (n * n * rc);
        const double gmMutual = 1.0 / (n * rc);
        gH1SelfIdx_ = solver_.addVccs(kNodeWV1, kNodeBPlusOtCt, kNodeWV1, kNodeBPlusOtCt, gmSelf);
        gH1FbIdx_ = solver_.addVccs(kNodeWV1, kNodeBPlusOtCt, kNodeSecInt, 0, gmMutual);
        gH1SecIdx_ = solver_.addVccs(kNodeSecInt, 0, kNodeWV1, kNodeBPlusOtCt, gmMutual);
        gH2SelfIdx_ = solver_.addVccs(kNodeBPlusOtCt, kNodeWV2, kNodeBPlusOtCt, kNodeWV2, gmSelf);
        gH2FbIdx_ = solver_.addVccs(kNodeBPlusOtCt, kNodeWV2, kNodeSecInt, 0, gmMutual);
        gH2SecIdx_ = solver_.addVccs(kNodeSecInt, 0, kNodeBPlusOtCt, kNodeWV2, gmMutual);

        solver_.addResistor(kNodeSecInt, 0, 0.5 * rc);
        rSecIdx_ = solver_.addResistor(kNodeSecInt, kNodeSpkOut, controls.secondaryResistanceOhms);
        rLoadIdx_ = solver_.addResistor(kNodeSpkOut, 0, controls.speakerOhms);

        // Global NFB & POWER RL2 (POWER PCB)
        solver_.addResistor(kNodeSpkOut, kNodeNfbM1, PowerAmpSchematicValues::kR25Ohms);
        solver_.addCapacitor(kNodeSpkOut, kNodeNfbM1, PowerAmpSchematicValues::kC22Farads);
        rRl2BotIdx_ = solver_.addResistor(kNodeSpkOut, kNodeNfbM1, PowerAmpSchematicValues::kSwitchClosedOhms);
        solver_.addResistor(kNodeNfbM1, kNodeNfbM2, PowerAmpSchematicValues::kR26Ohms);
        solver_.addCapacitor(kNodeNfbM1, kNodeNfbM2, PowerAmpSchematicValues::kC23Farads);
        solver_.addResistor(kNodeNfbM2, kNodeNfbC43, PowerAmpSchematicValues::kR42Ohms);
        solver_.addCapacitor(kNodeNfbC43, kNodePiNfb, PowerAmpSchematicValues::kC43Farads);
        solver_.addCapacitor(kNodePiNfb, kNodeNfbR41C42, PowerAmpSchematicValues::kC42Farads);
        solver_.addResistor(kNodeNfbR41C42, kNodeNfbR34R41, PowerAmpSchematicValues::kR41PwrOhms);
        solver_.addResistor(kNodeNfbR34R41, 0, PowerAmpSchematicValues::kR34PwrOhms);
        rRl2TopIdx_ = solver_.addResistor(kNodeNfbR34R41, 0, PowerAmpSchematicValues::kSwitchOpenOhms);

        // Bind nonlinear tubes: V4A, V4B (12AX7) and V1, V2 (6L6GC)
        constexpr std::size_t dim = kNodeCount + kVoltageSourceCount + kInductorCount;
        if (!v4a_.bind(kNodeV4aP - 1, kNodeV4aG - 1, kNodePiK - 1, dim, triodeParams) ||
            !v4b_.bind(kNodeV4bP - 1, kNodeV4bG - 1, kNodePiK - 1, dim, triodeParams) ||
            !v1_.bind(kNodeV1P - 1, kNodeV1G2 - 1, kNodeV1G1 - 1, kNodePaK - 1, dim, pentodeParams) ||
            !v2_.bind(kNodeV2P - 1, kNodeV2G2 - 1, kNodeV2G1 - 1, kNodePaK - 1, dim, pentodeParams)) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        solver_.addNonlinearStamp(v4a_.stamp());
        solver_.addNonlinearStamp(v4b_.stamp());
        solver_.addNonlinearStamp(v1_.stamp());
        solver_.addNonlinearStamp(v2_.stamp());

        const auto prepStatus = solver_.prepare(kNodeCount, dt, method);
        if (prepStatus != tweaker40::circuit::SolveStatus::Ok)
            return prepStatus;
        if (solver_.dimension() != dim)
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        prepared_ = true;
        preparedPrimaryInductanceHenries_ = controls.primaryInductanceHenries;
        prevInputVolts_ = 0.0;
        // 6L6 plates swing ~0-850 V across B+=445 V, so allow 50 V Newton steps by default.
        auto cfg = solver_.newtonConfig();
        cfg.detectRepeatedTransientStates = true;
        cfg.maxVoltageStep = std::max(cfg.maxVoltageStep, 50.0);
        cfg.maxIterations = std::max<std::size_t>(cfg.maxIterations, 80);
        solver_.setNewtonConfig(cfg);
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
        if (!solver_.setVoltageSourceValue(vHvRawIdx_, controls_.hvRawVolts) ||
            !solver_.setVoltageSourceValue(vBiasIdx_, controls_.biasVolts) ||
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

    bool setControls(const PowerAmpControls& controls) noexcept
    {
        if (!prepared_ || hasNonFiniteControl(controls) || !isValidControlRange(controls))
            return false;
        if (std::abs(controls.primaryInductanceHenries - preparedPrimaryInductanceHenries_) > 0.0)
            return false;
        if (controlsApplied_ && controlsEqual(controls_, controls))
            return true;

        const bool isModern = (controls.mode == PowerMode::Modern);
        const double n = halfPrimaryTurnsRatio(controls);
        const double rc = PowerAmpUncertainDefaults::kCouplerSeriesOhms;
        const double gmSelf = 1.0 / (n * n * rc);
        const double gmMutual = 1.0 / (n * rc);

        const bool ok =
            solver_.setVoltageSourceValue(vHvRawIdx_, controls.hvRawVolts) &&
            solver_.setVoltageSourceValue(vBiasIdx_, controls.biasVolts) &&
            solver_.setResistorValue(rSagIdx_, controls.sagResistanceOhms) &&
            solver_.setResistorValue(rPri1Idx_, controls.primaryResistanceOhms) &&
            solver_.setResistorValue(rPri2Idx_, controls.primaryResistanceOhms) &&
            solver_.setResistorValue(rCoreIdx_, controls.coreResistanceOhms) &&
            solver_.setResistorValue(rSecIdx_, controls.secondaryResistanceOhms) &&
            solver_.setResistorValue(rLoadIdx_, controls.speakerOhms) &&
            solver_.setResistorValue(
                rRl2BotIdx_,
                isModern ? PowerAmpSchematicValues::kSwitchOpenOhms : PowerAmpSchematicValues::kSwitchClosedOhms) &&
            solver_.setResistorValue(
                rRl2TopIdx_,
                isModern ? PowerAmpSchematicValues::kSwitchClosedOhms : PowerAmpSchematicValues::kSwitchOpenOhms) &&
            solver_.setVccsTransconductance(gH1SelfIdx_, gmSelf) &&
            solver_.setVccsTransconductance(gH1FbIdx_, gmMutual) &&
            solver_.setVccsTransconductance(gH1SecIdx_, gmMutual) &&
            solver_.setVccsTransconductance(gH2SelfIdx_, gmSelf) &&
            solver_.setVccsTransconductance(gH2FbIdx_, gmMutual) &&
            solver_.setVccsTransconductance(gH2SecIdx_, gmMutual);

        if (ok) {
            controls_ = controls;
            controlsApplied_ = true;
        }
        return ok;
    }

    tweaker40::circuit::SolveStatus processSample(double piInVolts, double& outputVolts) noexcept
    {
        if (!prepared_) {
            lastConverged_ = false;
            outputVolts = 0.0;
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }
        if (!std::isfinite(piInVolts)) {
            lastConverged_ = false;
            ++lastNonFiniteCount_;
            const double lastSafe = speakerOutVolts();
            outputVolts = std::isfinite(lastSafe) ? lastSafe : 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }

        solver_.setVoltageSourceValue(vInIdx_, piInVolts);
        auto status = solver_.stepTransient();
        if (status == tweaker40::circuit::SolveStatus::ConvergenceFailed)
            status = retrySteepNonlinearStep(piInVolts);

        lastConverged_ = (status == tweaker40::circuit::SolveStatus::Ok);
        if (status == tweaker40::circuit::SolveStatus::Ok)
            prevInputVolts_ = piInVolts;
        else if (status == tweaker40::circuit::SolveStatus::NonFinite)
            ++lastNonFiniteCount_;

        const double vOut = speakerOutVolts();
        if (!std::isfinite(vOut)) {
            ++lastNonFiniteCount_;
            lastConverged_ = false;
            outputVolts = 0.0;
            return tweaker40::circuit::SolveStatus::NonFinite;
        }
        outputVolts = vOut;
        return status;
    }

    double processSample(double piInVolts) noexcept
    {
        double outputVolts = 0.0;
        (void)processSample(piInVolts, outputVolts);
        return outputVolts;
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
    // Count of non-finite inputs or solver outputs since prepare() / resetToDc().
    std::size_t lastNonFiniteCount() const noexcept { return lastNonFiniteCount_; }
    tweaker40::circuit::SolveStatus lastStatus() const noexcept { return solver_.lastStatus(); }
    std::size_t lastIterations() const noexcept { return solver_.lastIterationCount(); }
    const PowerAmpControls& controls() const noexcept { return controls_; }

    double bPlusOtCtVolts() const noexcept { return solver_.nodeVoltage(kNodeBPlusOtCt); }
    double bPlusScreenVolts() const noexcept { return solver_.nodeVoltage(kNodeBPlusScreen); }
    double bPlusPiVolts() const noexcept { return solver_.nodeVoltage(kNodeBPlusPi); }
    double v4aPlateVolts() const noexcept { return solver_.nodeVoltage(kNodeV4aP); }
    double v4bPlateVolts() const noexcept { return solver_.nodeVoltage(kNodeV4bP); }
    double piCathodeVolts() const noexcept { return solver_.nodeVoltage(kNodePiK); }
    double piTailVolts() const noexcept { return solver_.nodeVoltage(kNodePiTail); }
    double piNfbVolts() const noexcept { return solver_.nodeVoltage(kNodePiNfb); }
    double v1Grid1Volts() const noexcept { return solver_.nodeVoltage(kNodeV1G1); }
    double v2Grid1Volts() const noexcept { return solver_.nodeVoltage(kNodeV2G1); }
    double v1ScreenVolts() const noexcept { return solver_.nodeVoltage(kNodeV1G2); }
    double v2ScreenVolts() const noexcept { return solver_.nodeVoltage(kNodeV2G2); }
    double v1PlateVolts() const noexcept { return solver_.nodeVoltage(kNodeV1P); }
    double v2PlateVolts() const noexcept { return solver_.nodeVoltage(kNodeV2P); }
    double cathodeSenseVolts() const noexcept { return solver_.nodeVoltage(kNodePaK); }
    double speakerOutVolts() const noexcept { return solver_.nodeVoltage(kNodeSpkOut); }

private:
    static constexpr std::size_t kInvalid = static_cast<std::size_t>(-1);
    static constexpr std::size_t kVoltageSourceCount = 3;
    static constexpr std::size_t kInductorCount = 2;

    static constexpr std::size_t kNodeHvRaw = 1;
    static constexpr std::size_t kNodeBPlusOtCt = 2;
    static constexpr std::size_t kNodeBPlusScreen = 3;
    static constexpr std::size_t kNodeBPlusPi = 4;
    static constexpr std::size_t kNodeVBias = 5;
    static constexpr std::size_t kNodePiIn = 6;
    static constexpr std::size_t kNodeV4aG = 7;
    static constexpr std::size_t kNodeV4aP = 8;
    static constexpr std::size_t kNodeV4bP = 9;
    static constexpr std::size_t kNodePiK = 10;
    static constexpr std::size_t kNodePiTail = 11;
    static constexpr std::size_t kNodePiNfb = 12;
    static constexpr std::size_t kNodeV4bG = 13;
    static constexpr std::size_t kNodeV2G1Pre = 14;
    static constexpr std::size_t kNodeV2G1 = 15;
    static constexpr std::size_t kNodeV1G1Pre = 16;
    static constexpr std::size_t kNodeV1G1 = 17;
    static constexpr std::size_t kNodeV1G2 = 18;
    static constexpr std::size_t kNodeV2G2 = 19;
    static constexpr std::size_t kNodeV1P = 20;
    static constexpr std::size_t kNodeV2P = 21;
    static constexpr std::size_t kNodePaK = 22;
    static constexpr std::size_t kNodeWV1 = 23;
    static constexpr std::size_t kNodeWV2 = 24;
    static constexpr std::size_t kNodeSecInt = 25;
    static constexpr std::size_t kNodeSpkOut = 26;
    static constexpr std::size_t kNodeNfbM1 = 27;
    static constexpr std::size_t kNodeNfbM2 = 28;
    static constexpr std::size_t kNodeNfbC43 = 29;
    static constexpr std::size_t kNodeNfbR41C42 = 30;
    static constexpr std::size_t kNodeNfbR34R41 = 31;
    static constexpr std::size_t kNodeCount = 31;

    static constexpr double tapOhms(ImpedanceTap tap) noexcept
    {
        switch (tap) {
        case ImpedanceTap::Ohms4: return 4.0;
        case ImpedanceTap::Ohms8: return 8.0;
        case ImpedanceTap::Ohms16: return 16.0;
        }
        return 8.0;
    }

    static double halfPrimaryTurnsRatio(const PowerAmpControls& c) noexcept
    {
        return 0.5 * std::sqrt(c.otPlateToPlateImpedanceOhms / tapOhms(c.impedanceTap));
    }

    static bool hasNonFiniteControl(const PowerAmpControls& c) noexcept
    {
        return !std::isfinite(c.speakerOhms) || !std::isfinite(c.hvRawVolts) ||
               !std::isfinite(c.biasVolts) || !std::isfinite(c.sagResistanceOhms) ||
               !std::isfinite(c.primaryInductanceHenries) || !std::isfinite(c.primaryResistanceOhms) ||
               !std::isfinite(c.coreResistanceOhms) || !std::isfinite(c.secondaryResistanceOhms) ||
               !std::isfinite(c.otPlateToPlateImpedanceOhms);
    }

    static bool isValidControlRange(const PowerAmpControls& c) noexcept
    {
        const bool validMode = (c.mode == PowerMode::Vintage || c.mode == PowerMode::Modern);
        const bool validTap = (c.impedanceTap == ImpedanceTap::Ohms4 ||
                               c.impedanceTap == ImpedanceTap::Ohms8 ||
                               c.impedanceTap == ImpedanceTap::Ohms16);
        return validMode && validTap &&
               c.speakerOhms > 0.0 && c.hvRawVolts > 0.0 &&
               c.sagResistanceOhms > 0.0 && c.primaryInductanceHenries > 0.0 &&
               c.primaryResistanceOhms > 0.0 && c.coreResistanceOhms > 0.0 &&
               c.secondaryResistanceOhms > 0.0 && c.otPlateToPlateImpedanceOhms > 0.0;
    }

    tweaker40::circuit::SolveStatus retrySteepNonlinearStep(double piInVolts) noexcept
    {
        // Step-cap and dt-substep fallback crosses steep 6L6 cutoff/grid-conduction knees cleanly.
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
        for (const double vStep : {100.0, 20.0, 2.0, 0.25}) {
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
            solver_.setVoltageSourceValue(vInIdx_, prevInputVolts_ + frac * (piInVolts - prevInputVolts_));
            status = tryStep(subDt, 50.0, 200);
            if (status == tweaker40::circuit::SolveStatus::ConvergenceFailed) {
                for (const double vStep : {100.0, 10.0, 1.0, 0.1}) {
                    status = tryStep(subDt, vStep, 500);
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
    tweaker40::circuit::devices::Triode12AX7Device v4a_;
    tweaker40::circuit::devices::Triode12AX7Device v4b_;
    tweaker40::circuit::devices::Pentode6L6Device v1_;
    tweaker40::circuit::devices::Pentode6L6Device v2_;
    PowerAmpControls controls_{};
    double preparedPrimaryInductanceHenries_ = PowerAmpUncertainDefaults::kPrimaryInductanceHenries;
    double prevInputVolts_ = 0.0;
    std::size_t lastNonFiniteCount_ = 0;

    std::size_t vHvRawIdx_ = kInvalid;
    std::size_t vBiasIdx_ = kInvalid;
    std::size_t vInIdx_ = kInvalid;
    std::size_t rSagIdx_ = kInvalid;
    std::size_t rPri1Idx_ = kInvalid;
    std::size_t rPri2Idx_ = kInvalid;
    std::size_t rCoreIdx_ = kInvalid;
    std::size_t rSecIdx_ = kInvalid;
    std::size_t rLoadIdx_ = kInvalid;
    std::size_t rRl2BotIdx_ = kInvalid;
    std::size_t rRl2TopIdx_ = kInvalid;
    std::size_t gH1SelfIdx_ = kInvalid;
    std::size_t gH1FbIdx_ = kInvalid;
    std::size_t gH1SecIdx_ = kInvalid;
    std::size_t gH2SelfIdx_ = kInvalid;
    std::size_t gH2FbIdx_ = kInvalid;
    std::size_t gH2SecIdx_ = kInvalid;
    bool prepared_ = false;
    bool controlsApplied_ = false;
    bool lastConverged_ = false;
};

} // namespace tweaker40::amp
