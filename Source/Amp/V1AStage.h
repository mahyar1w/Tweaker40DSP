#pragma once

#include "Circuit/Core/LinearMna.h"
#include "Circuit/Devices/Triode12AX7.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tweaker40::amp {

// Immutable component values transcribed from TWEAKER40-PRE (PRE1 PCB, grid D3-D7),
// matching CircuitData/input_stage_v1.json without inventing or altering schematic values.
struct V1ASchematicValues {
    static constexpr double kNominalBPlusMainVolts = 325.0; // Operating-point parameter from PRE1 B+ rail

    // Supply & plate decoupling (PRE1 D5-D7)
    static constexpr double kR43Ohms = 4700.0;
    static constexpr double kC44Farads = 10e-6;
    static constexpr double kR45Ohms = 100e3;
    static constexpr double kC47Farads = 470e-12;

    // Output coupling to V1B grid load (PRE1 D6)
    static constexpr double kC45Farads = 0.022e-6;
    static constexpr double kR33Ohms = 470e3;

    // V1A cathode bias & RL3 CLEAN/HOT switching (PRE1 D5)
    static constexpr double kR38Ohms = 2700.0;
    static constexpr double kC30Farads = 0.68e-6;
    static constexpr double kR18CleanOhms = 56e3;
    static constexpr double kR18HotClosedOhms = 1e-3; // RL3 de-energized 3R-2R closed across R18

    // V1A grid divider & stopper network (PRE1 D4-D5)
    static constexpr double kR21Ohms = 4.7e6;
    static constexpr double kR25Ohms = 10e3;
    static constexpr double kR24CleanOhms = 150e3;
    static constexpr double kR24HotOpenOhms = 1e12; // RL3 de-energized 3L-2L open
    static constexpr double kR31Ohms = 10e3;

    // Optional CH1 passive input network (PRE1 D3-D4: C2, C9/SW5, R12, VR2, C12/R11/SW4)
    static constexpr double kC2Farads = 1e-9;
    static constexpr double kC9Farads = 470e-12;
    static constexpr double kSw5DeepClosedOhms = 1e-3;
    static constexpr double kSw5TightOpenOhms = 1e12;
    static constexpr double kR12Ohms = 220e3;
    static constexpr double kVr2TotalOhms = 1e6;
    static constexpr double kVr2MinLegOhms = 1e-3;
    static constexpr double kR11Ohms = 10e6;
    static constexpr double kSw4BrightClosedOhms = 1e-3;
    static constexpr double kSw4NormalOpenOhms = 1e12;
    static constexpr double kC12Farads = 150e-12;
};

struct V1AConfig {
    bool hot = true;                       // RL3: true = HOT (de-energized), false = CLEAN (energized)
    bool includeCh1PassiveNetwork = false; // Enable CH1 C2/C9(SW5)/R12/VR2/C12(R11/SW4) front-end
    bool tight = false;                    // SW5: true = TIGHT (C9 active), false = DEEP (C9 shorted)
    bool bright = false;                   // SW4: true = BRIGHT (R11 shorted), false = NORMAL
    double gainWiper = 1.0;                // VR2 electrical wiper ratio in [0.0, 1.0] (taper law separate)
    double bPlusMainVolts = V1ASchematicValues::kNominalBPlusMainVolts;
    tweaker40::circuit::IntegrationMethod integrationMethod =
        tweaker40::circuit::IntegrationMethod::Trapezoidal;
    tweaker40::circuit::devices::Koren12AX7Params triodeParams{};
};

// First 12AX7 gain stage (TWEAKER40-PRE PRE1 PCB V-1 pins 6/7/8) backed by preallocated LinearMna.
class V1AStage {
public:
    V1AStage() = default;
    V1AStage(const V1AStage&) = delete;
    V1AStage& operator=(const V1AStage&) = delete;
    V1AStage(V1AStage&&) = delete;
    V1AStage& operator=(V1AStage&&) = delete;

    tweaker40::circuit::SolveStatus prepare(double sampleRateHz, const V1AConfig& config = {})
    {
        prepared_ = false;
        if (!std::isfinite(sampleRateHz) || !std::isfinite(config.bPlusMainVolts) ||
            !std::isfinite(config.gainWiper)) {
            return tweaker40::circuit::SolveStatus::NonFinite;
        }
        if (sampleRateHz <= 0.0 || config.bPlusMainVolts <= 0.0 ||
            config.gainWiper < 0.0 || config.gainWiper > 1.0) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        config_ = config;
        const double dt = 1.0 / sampleRateHz;

        solver_.resetTopology();
        r18Idx_ = kInvalid;
        r24Idx_ = kInvalid;
        rSw5Idx_ = kInvalid;
        rSw4Idx_ = kInvalid;
        rVr2TopIdx_ = kInvalid;
        rVr2BotIdx_ = kInvalid;

        // Supply & B+ decoupling: B_PLUS_MAIN -> R43 -> B_PLUS_V1 (C44 to AGND)
        vBpIdx_ = solver_.addVoltageSource(kNodeBPlusMain, 0, config_.bPlusMainVolts);
        solver_.addResistor(kNodeBPlusMain, kNodeBPlusV1, V1ASchematicValues::kR43Ohms);
        solver_.addCapacitor(kNodeBPlusV1, 0, V1ASchematicValues::kC44Farads);

        // Plate load & RF snubber: R45 || C47 between B_PLUS_V1 and V1A_PLATE
        solver_.addResistor(kNodeBPlusV1, kNodePlate, V1ASchematicValues::kR45Ohms);
        solver_.addCapacitor(kNodeBPlusV1, kNodePlate, V1ASchematicValues::kC47Farads);

        // Output coupling: C45 from V1A_PLATE to V1A_OUT, loaded by R33 to AGND
        solver_.addCapacitor(kNodePlate, kNodeOut, V1ASchematicValues::kC45Farads);
        solver_.addResistor(kNodeOut, 0, V1ASchematicValues::kR33Ohms);

        // Cathode bias & RL3 bypass: R38 || (C30 + R18/RL3_3R2R)
        solver_.addResistor(kNodeCathode, 0, V1ASchematicValues::kR38Ohms);
        solver_.addCapacitor(kNodeCathode, kNodeCathodeBypass, V1ASchematicValues::kC30Farads);
        r18Idx_ = solver_.addResistor(
            kNodeCathodeBypass, 0,
            config_.hot ? V1ASchematicValues::kR18HotClosedOhms : V1ASchematicValues::kR18CleanOhms);

        // Grid input network: GAIN_SEL_OUT -> R25 -> V1A_GRID_MID -> R31 -> V1A_GRID; R24/RL3 to AGND
        solver_.addResistor(kNodeGainSelOut, 0, V1ASchematicValues::kR21Ohms);
        solver_.addResistor(kNodeGainSelOut, kNodeGridMid, V1ASchematicValues::kR25Ohms);
        r24Idx_ = solver_.addResistor(
            kNodeGridMid, 0,
            config_.hot ? V1ASchematicValues::kR24HotOpenOhms : V1ASchematicValues::kR24CleanOhms);
        solver_.addResistor(kNodeGridMid, kNodeGrid, V1ASchematicValues::kR31Ohms);

        std::size_t nodeCount = kBaseNodeCount;
        if (config_.includeCh1PassiveNetwork) {
            nodeCount = kCh1NodeCount;
            vInIdx_ = solver_.addVoltageSource(kNodeCh1In, 0, 0.0);

            solver_.addCapacitor(kNodeCh1In, kNodeTightMid, V1ASchematicValues::kC2Farads);
            solver_.addCapacitor(kNodeTightMid, kNodeTightOut, V1ASchematicValues::kC9Farads);
            rSw5Idx_ = solver_.addResistor(
                kNodeTightMid, kNodeTightOut,
                config_.tight ? V1ASchematicValues::kSw5TightOpenOhms : V1ASchematicValues::kSw5DeepClosedOhms);
            solver_.addResistor(kNodeTightOut, kNodeBrightIn, V1ASchematicValues::kR12Ohms);

            solver_.addResistor(kNodeBrightIn, kNodeBrightSw, V1ASchematicValues::kR11Ohms);
            rSw4Idx_ = solver_.addResistor(
                kNodeBrightIn, kNodeBrightSw,
                config_.bright ? V1ASchematicValues::kSw4BrightClosedOhms : V1ASchematicValues::kSw4NormalOpenOhms);
            solver_.addCapacitor(kNodeBrightSw, kNodeGainSelOut, V1ASchematicValues::kC12Farads);

            const auto [topOhms, botOhms] = potLegs(config_.gainWiper);
            rVr2TopIdx_ = solver_.addResistor(kNodeBrightIn, kNodeGainSelOut, topOhms);
            rVr2BotIdx_ = solver_.addResistor(kNodeGainSelOut, 0, botOhms);
        } else {
            vInIdx_ = solver_.addVoltageSource(kNodeGainSelOut, 0, 0.0);
        }

        const std::size_t dim = nodeCount + kVoltageSourceCount;
        if (!triode_.bind(kNodePlate - 1, kNodeGrid - 1, kNodeCathode - 1, dim, config_.triodeParams))
            return tweaker40::circuit::SolveStatus::InvalidTopology;

        solver_.addNonlinearStamp(triode_.stamp());

        const auto prepStatus = solver_.prepare(nodeCount, dt, config_.integrationMethod);
        if (prepStatus != tweaker40::circuit::SolveStatus::Ok)
            return prepStatus;
        if (solver_.dimension() != dim ||
            solver_.unknownIndexForNode(kNodePlate) != kNodePlate - 1 ||
            solver_.unknownIndexForNode(kNodeGrid) != kNodeGrid - 1 ||
            solver_.unknownIndexForNode(kNodeCathode) != kNodeCathode - 1) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        prepared_ = true;
        return solveDcOperatingPoint();
    }

    tweaker40::circuit::SolveStatus solveDcOperatingPoint() noexcept
    {
        if (!prepared_)
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        if (!solver_.setVoltageSourceValue(vBpIdx_, config_.bPlusMainVolts) ||
            !solver_.setVoltageSourceValue(vInIdx_, 0.0)) {
            return tweaker40::circuit::SolveStatus::InvalidTopology;
        }

        // Cold DC starts from 0 V; allow stepping up to B+ = 325 V before restoring transient limits.
        const auto savedCfg = solver_.newtonConfig();
        auto dcCfg = savedCfg;
        dcCfg.maxIterations = std::max<std::size_t>(savedCfg.maxIterations, 200);
        dcCfg.maxVoltageStep = std::max(savedCfg.maxVoltageStep, 25.0);
        solver_.setNewtonConfig(dcCfg);
        const auto status = solver_.solveDc();
        solver_.setNewtonConfig(savedCfg);
        return status;
    }

    void resetState() noexcept
    {
        solver_.resetState();
    }

    bool setHot(bool hot) noexcept
    {
        if (!prepared_)
            return false;
        const bool ok1 = solver_.setResistorValue(
            r18Idx_, hot ? V1ASchematicValues::kR18HotClosedOhms : V1ASchematicValues::kR18CleanOhms);
        const bool ok2 = solver_.setResistorValue(
            r24Idx_, hot ? V1ASchematicValues::kR24HotOpenOhms : V1ASchematicValues::kR24CleanOhms);
        if (ok1 && ok2)
            config_.hot = hot;
        return ok1 && ok2;
    }

    bool setTight(bool tight) noexcept
    {
        if (!prepared_ || !config_.includeCh1PassiveNetwork)
            return false;
        const bool ok = solver_.setResistorValue(
            rSw5Idx_, tight ? V1ASchematicValues::kSw5TightOpenOhms : V1ASchematicValues::kSw5DeepClosedOhms);
        if (ok)
            config_.tight = tight;
        return ok;
    }

    bool setBright(bool bright) noexcept
    {
        if (!prepared_ || !config_.includeCh1PassiveNetwork)
            return false;
        const bool ok = solver_.setResistorValue(
            rSw4Idx_, bright ? V1ASchematicValues::kSw4BrightClosedOhms : V1ASchematicValues::kSw4NormalOpenOhms);
        if (ok)
            config_.bright = bright;
        return ok;
    }

    bool setGainWiper(double gainWiper) noexcept
    {
        if (!prepared_ || !config_.includeCh1PassiveNetwork ||
            !std::isfinite(gainWiper) || gainWiper < 0.0 || gainWiper > 1.0) {
            return false;
        }
        const auto [topOhms, botOhms] = potLegs(gainWiper);
        const bool ok = solver_.setResistorValue(rVr2TopIdx_, topOhms) &&
                        solver_.setResistorValue(rVr2BotIdx_, botOhms);
        if (ok)
            config_.gainWiper = gainWiper;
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
        const auto status = solver_.stepTransient();
        outputVolts = outputVoltage();
        return status;
    }

    bool isPrepared() const noexcept { return prepared_; }
    tweaker40::circuit::SolveStatus lastStatus() const noexcept { return solver_.lastStatus(); }
    std::size_t lastIterations() const noexcept { return solver_.lastIterationCount(); }
    const V1AConfig& config() const noexcept { return config_; }

    double bPlusV1Voltage() const noexcept { return solver_.nodeVoltage(kNodeBPlusV1); }
    double plateVoltage() const noexcept { return solver_.nodeVoltage(kNodePlate); }
    double cathodeVoltage() const noexcept { return solver_.nodeVoltage(kNodeCathode); }
    double gridVoltage() const noexcept { return solver_.nodeVoltage(kNodeGrid); }
    double outputVoltage() const noexcept { return solver_.nodeVoltage(kNodeOut); }

private:
    static constexpr std::size_t kInvalid = static_cast<std::size_t>(-1);
    static constexpr std::size_t kVoltageSourceCount = 2;

    static constexpr std::size_t kNodeBPlusMain = 1;
    static constexpr std::size_t kNodeBPlusV1 = 2;
    static constexpr std::size_t kNodePlate = 3;
    static constexpr std::size_t kNodeCathode = 4;
    static constexpr std::size_t kNodeCathodeBypass = 5;
    static constexpr std::size_t kNodeGridMid = 6;
    static constexpr std::size_t kNodeGrid = 7;
    static constexpr std::size_t kNodeOut = 8;
    static constexpr std::size_t kNodeGainSelOut = 9;
    static constexpr std::size_t kBaseNodeCount = 9;

    static constexpr std::size_t kNodeCh1In = 10;
    static constexpr std::size_t kNodeTightMid = 11;
    static constexpr std::size_t kNodeTightOut = 12;
    static constexpr std::size_t kNodeBrightIn = 13;
    static constexpr std::size_t kNodeBrightSw = 14;
    static constexpr std::size_t kCh1NodeCount = 14;

    struct PotLegs {
        double topOhms;
        double botOhms;
    };

    static PotLegs potLegs(double wiper) noexcept
    {
        return {
            std::max(V1ASchematicValues::kVr2MinLegOhms, (1.0 - wiper) * V1ASchematicValues::kVr2TotalOhms),
            std::max(V1ASchematicValues::kVr2MinLegOhms, wiper * V1ASchematicValues::kVr2TotalOhms),
        };
    }

    tweaker40::circuit::LinearMna solver_;
    tweaker40::circuit::devices::Triode12AX7Device triode_;
    V1AConfig config_{};

    std::size_t vBpIdx_ = kInvalid;
    std::size_t vInIdx_ = kInvalid;
    std::size_t r18Idx_ = kInvalid;
    std::size_t r24Idx_ = kInvalid;
    std::size_t rSw5Idx_ = kInvalid;
    std::size_t rSw4Idx_ = kInvalid;
    std::size_t rVr2TopIdx_ = kInvalid;
    std::size_t rVr2BotIdx_ = kInvalid;
    bool prepared_ = false;
};

} // namespace tweaker40::amp
