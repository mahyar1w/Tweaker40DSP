#pragma once

#include "Circuit/Interface.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tweaker40::circuit {

enum class SolveStatus {
    Ok,
    Singular,
    NonFinite,
    InvalidTopology,
    ConvergenceFailed,
};

enum class IntegrationMethod {
    Trapezoidal,
    BackwardEuler,
};

struct NewtonConfig {
    std::size_t maxIterations = 50;
    double residualAbsTol = 1e-9;
    double updateAbsTol = 1e-7;
    double maxVoltageStep = 5.0;
    // Opt in only when nonlinear stamps give the same result for identical unknowns.
    bool detectRepeatedTransientStates = false;
};

// Modified Nodal Analysis linear solver: unknowns are [v_1..v_N, i_V0..i_V(M-1), i_L0..i_L(K-1)] with ground node 0 eliminated.
class LinearMna {
public:
    static constexpr std::size_t kInvalidIndex = static_cast<std::size_t>(-1);
    static constexpr std::size_t kMaxWoodburyPorts = 32;
    // Relative pivot floor tolerates MOhm/pF scaling (~1e12 span) while catching rank-deficient topologies.
    static constexpr double kSingularRelTol = 1e-13;

    void resetTopology()
    {
        resistors_.clear();
        capacitors_.clear();
        inductors_.clear();
        voltageSources_.clear();
        currentSources_.clear();
        vccses_.clear();
        nonlinearStamps_.clear();
        matrix_.clear();
        rhs_.clear();
        baseMatrix_.clear();
        baseRhs_.clear();
        residual_.clear();
        delta_.clear();
        trial_.clear();
        candidate_.clear();
        solution_.clear();
        pivots_.clear();
        rowScale_.clear();
        capStates_.clear();
        indStates_.clear();
        capGEq_.clear();
        indREq_.clear();
        nlMask_.clear();
        nlIndices_.clear();
        luMatrix_.clear();
        luPivots_.clear();
        luRowScale_.clear();
        gFullT_.clear();
        gST_.clear();
        gCapT_.clear();
        capIHist_.clear();
        gSS_.clear();
        gSST_.clear();
        xLinS_.clear();
        xS_.clear();
        fS_.clear();
        yS_.clear();
        jS_.clear();
        wMat_.clear();
        wRhs_.clear();
        deltaS_.clear();
        wPivots_.clear();
        wRowScale_.clear();
        effRhs_.clear();
        nodeCount_ = 0;
        dimension_ = 0;
        timeStepSeconds_ = 0.0;
        cachedTimeStepSeconds_ = 0.0;
        cachedCompanionDt_ = 0.0;
        prepared_ = false;
        nlProbed_ = false;
        linearMatrixDirty_ = true;
        linearCacheValid_ = false;
        companionCacheValid_ = false;
        woodburyValid_ = false;
        woodburyActive_ = false;
        cachedIncludeCapacitors_ = false;
        lastIterations_ = 0;
        lastStatus_ = SolveStatus::InvalidTopology;
    }

    std::size_t addResistor(std::size_t nodeA, std::size_t nodeB, double resistanceOhms)
    {
        prepared_ = false;
        resistors_.push_back({nodeA, nodeB, resistanceOhms});
        return resistors_.size() - 1;
    }

    std::size_t addCapacitor(std::size_t nodeA, std::size_t nodeB, double capacitanceFarads)
    {
        prepared_ = false;
        capacitors_.push_back({nodeA, nodeB, capacitanceFarads});
        return capacitors_.size() - 1;
    }

    // Ideal inductor adding branch current unknown i_L flowing nodeA -> nodeB; acts as a short in DC.
    std::size_t addInductor(std::size_t nodeA, std::size_t nodeB, double inductanceHenries)
    {
        prepared_ = false;
        inductors_.push_back({nodeA, nodeB, inductanceHenries});
        return inductors_.size() - 1;
    }

    // Ideal voltage source enforcing v(posNode) - v(negNode) = voltageVolts; current flows posNode -> negNode.
    std::size_t addVoltageSource(std::size_t posNode, std::size_t negNode, double initialVoltageVolts = 0.0)
    {
        prepared_ = false;
        voltageSources_.push_back({posNode, negNode, initialVoltageVolts});
        return voltageSources_.size() - 1;
    }

    // Ideal current source with current flowing from fromNode into the source and exiting at toNode (SPICE I n+ n-).
    std::size_t addCurrentSource(std::size_t fromNode, std::size_t toNode, double initialCurrentAmps = 0.0)
    {
        prepared_ = false;
        currentSources_.push_back({fromNode, toNode, initialCurrentAmps});
        return currentSources_.size() - 1;
    }

    // Linear VCCS: I = gm * (V(ctrlPosNode) - V(ctrlNegNode)) leaving outFromNode and entering outToNode.
    std::size_t addVccs(std::size_t outFromNode,
                        std::size_t outToNode,
                        std::size_t ctrlPosNode,
                        std::size_t ctrlNegNode,
                        double transconductanceSiemens)
    {
        prepared_ = false;
        vccses_.push_back({outFromNode, outToNode, ctrlPosNode, ctrlNegNode, transconductanceSiemens});
        return vccses_.size() - 1;
    }

    // Registers a nonlinear device callback evaluated during Newton-Raphson; invalidates prepared state.
    std::size_t addNonlinearStamp(NonlinearStamp stamp)
    {
        prepared_ = false;
        nonlinearStamps_.push_back(stamp);
        return nonlinearStamps_.size() - 1;
    }

    SolveStatus prepare(std::size_t nodeCount,
                        double timeStepSeconds,
                        IntegrationMethod method = IntegrationMethod::Trapezoidal)
    {
        prepared_ = false;
        lastIterations_ = 0;

        if (!std::isfinite(timeStepSeconds)) {
            lastStatus_ = SolveStatus::NonFinite;
            return lastStatus_;
        }
        if (nodeCount == 0 || timeStepSeconds <= 0.0) {
            lastStatus_ = SolveStatus::InvalidTopology;
            return lastStatus_;
        }

        for (const auto& r : resistors_) {
            if (!std::isfinite(r.resistanceOhms)) {
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (r.nodeA > nodeCount || r.nodeB > nodeCount || r.resistanceOhms <= 0.0) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }
        for (const auto& c : capacitors_) {
            if (!std::isfinite(c.capacitanceFarads)) {
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (c.nodeA > nodeCount || c.nodeB > nodeCount || c.capacitanceFarads <= 0.0) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }
        for (const auto& ind : inductors_) {
            if (!std::isfinite(ind.inductanceHenries)) {
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (ind.nodeA > nodeCount || ind.nodeB > nodeCount || ind.inductanceHenries <= 0.0) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }
        for (const auto& v : voltageSources_) {
            if (v.posNode > nodeCount || v.negNode > nodeCount) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }
        for (const auto& i : currentSources_) {
            if (i.fromNode > nodeCount || i.toNode > nodeCount) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }
        for (const auto& vccs : vccses_) {
            if (!std::isfinite(vccs.transconductanceSiemens)) {
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (vccs.outFromNode > nodeCount || vccs.outToNode > nodeCount ||
                vccs.ctrlPosNode > nodeCount || vccs.ctrlNegNode > nodeCount) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }
        for (const auto& nl : nonlinearStamps_) {
            if (nl.evaluate == nullptr) {
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }

        nodeCount_ = nodeCount;
        dimension_ = nodeCount + voltageSources_.size() + inductors_.size();
        timeStepSeconds_ = timeStepSeconds;
        method_ = method;

        matrix_.assign(dimension_ * dimension_, 0.0);
        rhs_.assign(dimension_, 0.0);
        baseMatrix_.assign(dimension_ * dimension_, 0.0);
        baseRhs_.assign(dimension_, 0.0);
        residual_.assign(dimension_, 0.0);
        delta_.assign(dimension_, 0.0);
        trial_.assign(dimension_, 0.0);
        candidate_.assign(dimension_, 0.0);
        solution_.assign(dimension_, 0.0);
        pivots_.assign(dimension_, 0);
        rowScale_.assign(dimension_, 0.0);
        capStates_.assign(capacitors_.size(), ReactiveState{});
        indStates_.assign(inductors_.size(), ReactiveState{});
        capGEq_.assign(capacitors_.size(), 0.0);
        indREq_.assign(inductors_.size(), 0.0);
        companionCacheValid_ = false;
        cachedCompanionDt_ = 0.0;
        (void)ensureCompanionCache(timeStepSeconds);

        linearMatrixDirty_ = true;
        linearCacheValid_ = false;
        woodburyValid_ = false;
        woodburyActive_ = false;
        cachedIncludeCapacitors_ = false;
        cachedTimeStepSeconds_ = 0.0;

        nlMask_.assign(dimension_, 0);
        nlIndices_.clear();
        nlIndices_.reserve(dimension_);

        std::size_t maxWoodburyK = 0;
        if (nonlinearStamps_.empty()) {
            nlProbed_ = true;
        } else {
            nlProbed_ = probeNonlinearPorts();
            if (nlProbed_) {
                const std::size_t kCount = nlIndices_.size();
                if (kCount > 0 && kCount < dimension_ && kCount <= kMaxWoodburyPorts)
                    maxWoodburyK = kCount;
            } else if (dimension_ > 1) {
                // Defer probing to first solve when device stamps bind after prepare().
                maxWoodburyK = std::min(dimension_ - 1, kMaxWoodburyPorts);
            }
        }

        if (maxWoodburyK > 0) {
            luMatrix_.assign(dimension_ * dimension_, 0.0);
            luPivots_.assign(dimension_, 0);
            luRowScale_.assign(dimension_, 0.0);
            gFullT_.assign(dimension_ * dimension_, 0.0);
            gST_.assign(maxWoodburyK * dimension_, 0.0);
            gCapT_.assign(capacitors_.size() * dimension_, 0.0);
            capIHist_.assign(capacitors_.size(), 0.0);
            gSS_.assign(maxWoodburyK * maxWoodburyK, 0.0);
            gSST_.assign(maxWoodburyK * maxWoodburyK, 0.0);
            xLinS_.assign(maxWoodburyK, 0.0);
            xS_.assign(maxWoodburyK, 0.0);
            fS_.assign(maxWoodburyK, 0.0);
            yS_.assign(maxWoodburyK, 0.0);
            jS_.assign(maxWoodburyK * maxWoodburyK, 0.0);
            wMat_.assign(maxWoodburyK * maxWoodburyK, 0.0);
            wRhs_.assign(maxWoodburyK, 0.0);
            deltaS_.assign(maxWoodburyK, 0.0);
            wPivots_.assign(maxWoodburyK, 0);
            wRowScale_.assign(maxWoodburyK, 0.0);
            effRhs_.assign(dimension_, 0.0);
        } else {
            luMatrix_.clear();
            luPivots_.clear();
            luRowScale_.clear();
            gFullT_.clear();
            gST_.clear();
            gCapT_.clear();
            capIHist_.clear();
            gSS_.clear();
            gSST_.clear();
            xLinS_.clear();
            xS_.clear();
            fS_.clear();
            yS_.clear();
            jS_.clear();
            wMat_.clear();
            wRhs_.clear();
            deltaS_.clear();
            wPivots_.clear();
            wRowScale_.clear();
            effRhs_.clear();
        }

        prepared_ = true;
        lastStatus_ = SolveStatus::Ok;
        return lastStatus_;
    }

    void resetState() noexcept
    {
        std::fill(solution_.begin(), solution_.end(), 0.0);
        std::fill(candidate_.begin(), candidate_.end(), 0.0);
        std::fill(trial_.begin(), trial_.end(), 0.0);
        std::fill(residual_.begin(), residual_.end(), 0.0);
        std::fill(delta_.begin(), delta_.end(), 0.0);
        std::fill(capStates_.begin(), capStates_.end(), ReactiveState{});
        std::fill(indStates_.begin(), indStates_.end(), ReactiveState{});
        lastIterations_ = 0;
    }

    bool setResistorValue(std::size_t resistorIndex, double resistanceOhms) noexcept
    {
        if (!prepared_ || resistorIndex >= resistors_.size())
            return false;
        if (!std::isfinite(resistanceOhms) || resistanceOhms <= 0.0)
            return false;
        if (std::abs(resistors_[resistorIndex].resistanceOhms - resistanceOhms) > 0.0) {
            resistors_[resistorIndex].resistanceOhms = resistanceOhms;
            linearMatrixDirty_ = true;
        }
        return true;
    }

    bool setVccsTransconductance(std::size_t vccsIndex, double transconductanceSiemens) noexcept
    {
        if (!prepared_ || vccsIndex >= vccses_.size())
            return false;
        if (!std::isfinite(transconductanceSiemens))
            return false;
        if (std::abs(vccses_[vccsIndex].transconductanceSiemens - transconductanceSiemens) > 0.0) {
            vccses_[vccsIndex].transconductanceSiemens = transconductanceSiemens;
            linearMatrixDirty_ = true;
        }
        return true;
    }

    void setNewtonConfig(NewtonConfig config) noexcept { newtonConfig_ = config; }
    NewtonConfig newtonConfig() const noexcept { return newtonConfig_; }
    std::size_t lastIterationCount() const noexcept { return lastIterations_; }

    bool setVoltageSourceValue(std::size_t sourceIndex, double voltageVolts) noexcept
    {
        if (sourceIndex >= voltageSources_.size())
            return false;
        voltageSources_[sourceIndex].voltageVolts = voltageVolts;
        return true;
    }

    bool setCurrentSourceValue(std::size_t sourceIndex, double currentAmps) noexcept
    {
        if (sourceIndex >= currentSources_.size())
            return false;
        currentSources_[sourceIndex].currentAmps = currentAmps;
        return true;
    }

    SolveStatus solveDc() noexcept
    {
        return solveSystem(false, timeStepSeconds_);
    }

    SolveStatus stepTransient() noexcept
    {
        return stepTransient(timeStepSeconds_);
    }

    SolveStatus stepTransient(double timeStepSeconds) noexcept
    {
        return solveSystem(true, timeStepSeconds);
    }

    // Stamps linear MNA equations A * x = rhs matching Interface.h unknown ordering and row-major storage.
    SolveStatus assembleLinearSystem(std::span<double> matrix,
                                     std::span<double> rhs,
                                     bool includeCapacitors,
                                     double timeStepSeconds) const noexcept
    {
        if (!prepared_)
            return SolveStatus::InvalidTopology;
        if (matrix.size() != dimension_ * dimension_ || rhs.size() != dimension_)
            return SolveStatus::InvalidTopology;

        std::fill(matrix.begin(), matrix.end(), 0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);

        for (const auto& r : resistors_) {
            const double g = 1.0 / r.resistanceOhms;
            if (!std::isfinite(g))
                return SolveStatus::NonFinite;
            stampConductance(matrix, r.nodeA, r.nodeB, g);
        }

        for (const auto& vccs : vccses_) {
            if (!std::isfinite(vccs.transconductanceSiemens))
                return SolveStatus::NonFinite;
            stampVccs(matrix, vccs);
        }

        for (const auto& src : currentSources_) {
            if (!std::isfinite(src.currentAmps))
                return SolveStatus::NonFinite;
            stampCurrentSource(rhs, src.fromNode, src.toNode, src.currentAmps);
        }

        for (std::size_t k = 0; k < voltageSources_.size(); ++k) {
            const auto& src = voltageSources_[k];
            if (!std::isfinite(src.voltageVolts))
                return SolveStatus::NonFinite;
            const std::size_t branchIdx = nodeCount_ + k;
            stampBranchIncidence(matrix, src.posNode, src.negNode, branchIdx);
            rhs[branchIdx] += src.voltageVolts;
        }

        for (std::size_t k = 0; k < inductors_.size(); ++k) {
            const auto& ind = inductors_[k];
            const std::size_t branchIdx = nodeCount_ + voltageSources_.size() + k;
            stampBranchIncidence(matrix, ind.nodeA, ind.nodeB, branchIdx);
        }

        if (includeCapacitors) {
            if (!std::isfinite(timeStepSeconds))
                return SolveStatus::NonFinite;
            if (timeStepSeconds <= 0.0)
                return SolveStatus::InvalidTopology;

            for (std::size_t k = 0; k < capacitors_.size(); ++k) {
                const auto& c = capacitors_[k];
                const auto [gEq, iHist] = capacitorCompanion(c, capStates_[k], timeStepSeconds);
                if (!std::isfinite(gEq) || !std::isfinite(iHist))
                    return SolveStatus::NonFinite;
                stampConductance(matrix, c.nodeA, c.nodeB, gEq);
                // Current leaves nodeA as i_C = gEq*(vA - vB) - iHist, matching a source from nodeB -> nodeA.
                stampCurrentSource(rhs, c.nodeB, c.nodeA, iHist);
            }

            for (std::size_t k = 0; k < inductors_.size(); ++k) {
                const auto& ind = inductors_[k];
                const auto [rEq, vHist] = inductorCompanion(ind, indStates_[k], timeStepSeconds);
                if (!std::isfinite(rEq) || !std::isfinite(vHist))
                    return SolveStatus::NonFinite;
                const std::size_t branchIdx = nodeCount_ + voltageSources_.size() + k;
                matrix[branchIdx * dimension_ + branchIdx] -= rEq;
                rhs[branchIdx] -= vHist;
            }
        }

        return SolveStatus::Ok;
    }

    // Solves dense row-major A * x = b in-place using scaled partial-pivoting Gaussian elimination.
    static SolveStatus solveDenseSystem(std::span<double> matrix,
                                        std::span<double> rhs,
                                        std::span<double> solution,
                                        std::span<std::size_t> pivots,
                                        std::span<double> rowScale) noexcept
    {
        const std::size_t n = rhs.size();
        if (n == 0 || matrix.size() != n * n || solution.size() != n ||
            pivots.size() != n || rowScale.size() != n) {
            return SolveStatus::InvalidTopology;
        }

        for (std::size_t i = 0; i < n; ++i) {
            pivots[i] = i;
            if (!std::isfinite(rhs[i]))
                return SolveStatus::NonFinite;
            double maxAbs = 0.0;
            const std::size_t rowOffset = i * n;
            for (std::size_t j = 0; j < n; ++j) {
                const double val = matrix[rowOffset + j];
                if (!std::isfinite(val))
                    return SolveStatus::NonFinite;
                maxAbs = std::max(maxAbs, std::abs(val));
            }
            if (std::abs(maxAbs) <= 0.0)
                return SolveStatus::Singular;
            rowScale[i] = maxAbs;
        }

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t bestPos = k;
            double bestRatio = -1.0;
            for (std::size_t i = k; i < n; ++i) {
                const std::size_t row = pivots[i];
                const double val = matrix[row * n + k];
                if (!std::isfinite(val))
                    return SolveStatus::NonFinite;
                const double ratio = std::abs(val) / rowScale[row];
                if (ratio > bestRatio) {
                    bestRatio = ratio;
                    bestPos = i;
                }
            }

            const std::size_t pivRow = pivots[bestPos];
            const double pivVal = matrix[pivRow * n + k];
            if (!std::isfinite(pivVal))
                return SolveStatus::NonFinite;
            if (std::abs(pivVal) <= kSingularRelTol * rowScale[pivRow])
                return SolveStatus::Singular;

            std::swap(pivots[k], pivots[bestPos]);

            for (std::size_t i = k + 1; i < n; ++i) {
                const std::size_t row = pivots[i];
                const double entry = matrix[row * n + k];
                if (std::abs(entry) <= 0.0)
                    continue;
                const double factor = entry / pivVal;
                if (!std::isfinite(factor))
                    return SolveStatus::NonFinite;
                matrix[row * n + k] = 0.0;
                for (std::size_t j = k + 1; j < n; ++j) {
                    const double updated = matrix[row * n + j] - factor * matrix[pivRow * n + j];
                    if (!std::isfinite(updated))
                        return SolveStatus::NonFinite;
                    matrix[row * n + j] = updated;
                }
                const double updatedRhs = rhs[row] - factor * rhs[pivRow];
                if (!std::isfinite(updatedRhs))
                    return SolveStatus::NonFinite;
                rhs[row] = updatedRhs;
            }
        }

        for (std::size_t idx = n; idx-- > 0;) {
            const std::size_t row = pivots[idx];
            double sum = rhs[row];
            for (std::size_t j = idx + 1; j < n; ++j) {
                sum -= matrix[row * n + j] * solution[j];
            }
            const double xi = sum / matrix[row * n + idx];
            if (!std::isfinite(xi))
                return SolveStatus::NonFinite;
            solution[idx] = xi;
        }

        return SolveStatus::Ok;
    }

    bool isPrepared() const noexcept { return prepared_; }
    bool isWoodburyActive() const noexcept { return woodburyActive_; }
    std::size_t nonlinearPortCount() const noexcept { return nlIndices_.size(); }
    SolveStatus lastStatus() const noexcept { return lastStatus_; }
    std::size_t nodeCount() const noexcept { return nodeCount_; }
    std::size_t voltageSourceCount() const noexcept { return voltageSources_.size(); }
    std::size_t capacitorCount() const noexcept { return capacitors_.size(); }
    std::size_t inductorCount() const noexcept { return inductors_.size(); }
    std::size_t dimension() const noexcept { return dimension_; }
    double timeStepSeconds() const noexcept { return timeStepSeconds_; }
    IntegrationMethod integrationMethod() const noexcept { return method_; }

    std::size_t unknownIndexForNode(std::size_t node) const noexcept
    {
        return (prepared_ && node >= 1 && node <= nodeCount_) ? (node - 1) : kInvalidIndex;
    }

    std::size_t unknownIndexForVoltageSource(std::size_t sourceIndex) const noexcept
    {
        return (prepared_ && sourceIndex < voltageSources_.size()) ? (nodeCount_ + sourceIndex) : kInvalidIndex;
    }

    std::size_t unknownIndexForInductor(std::size_t indIndex) const noexcept
    {
        return (prepared_ && indIndex < inductors_.size())
                   ? (nodeCount_ + voltageSources_.size() + indIndex)
                   : kInvalidIndex;
    }

    double nodeVoltage(std::size_t node) const noexcept
    {
        return (node == 0 || node > nodeCount_ || solution_.empty()) ? 0.0 : solution_[node - 1];
    }

    double voltageSourceCurrent(std::size_t sourceIndex) const noexcept
    {
        if (sourceIndex >= voltageSources_.size())
            return 0.0;
        const std::size_t idx = nodeCount_ + sourceIndex;
        return idx < solution_.size() ? solution_[idx] : 0.0;
    }

    double capacitorVoltage(std::size_t capIndex) const noexcept
    {
        return capIndex < capStates_.size() ? capStates_[capIndex].vPrev : 0.0;
    }

    double capacitorCurrent(std::size_t capIndex) const noexcept
    {
        return capIndex < capStates_.size() ? capStates_[capIndex].iPrev : 0.0;
    }

    double inductorVoltage(std::size_t indIndex) const noexcept
    {
        return indIndex < indStates_.size() ? indStates_[indIndex].vPrev : 0.0;
    }

    double inductorCurrent(std::size_t indIndex) const noexcept
    {
        return indIndex < indStates_.size() ? indStates_[indIndex].iPrev : 0.0;
    }

    std::span<const double> unknowns() const noexcept { return solution_; }

private:
    struct Resistor {
        std::size_t nodeA;
        std::size_t nodeB;
        double resistanceOhms;
    };

    struct Capacitor {
        std::size_t nodeA;
        std::size_t nodeB;
        double capacitanceFarads;
    };

    struct Inductor {
        std::size_t nodeA;
        std::size_t nodeB;
        double inductanceHenries;
    };

    struct VoltageSource {
        std::size_t posNode;
        std::size_t negNode;
        double voltageVolts;
    };

    struct CurrentSource {
        std::size_t fromNode;
        std::size_t toNode;
        double currentAmps;
    };

    struct Vccs {
        std::size_t outFromNode;
        std::size_t outToNode;
        std::size_t ctrlPosNode;
        std::size_t ctrlNegNode;
        double transconductanceSiemens;
    };

    struct ReactiveState {
        double vPrev = 0.0;
        double iPrev = 0.0;
    };

    static double readNodeVoltage(std::span<const double> unknowns, std::size_t node) noexcept
    {
        return (node == 0) ? 0.0 : unknowns[node - 1];
    }

    void stampConductance(std::span<double> matrix, std::size_t nodeA, std::size_t nodeB, double g) const noexcept
    {
        if (nodeA > 0) {
            const std::size_t a = nodeA - 1;
            matrix[a * dimension_ + a] += g;
        }
        if (nodeB > 0) {
            const std::size_t b = nodeB - 1;
            matrix[b * dimension_ + b] += g;
        }
        if (nodeA > 0 && nodeB > 0) {
            const std::size_t a = nodeA - 1;
            const std::size_t b = nodeB - 1;
            matrix[a * dimension_ + b] -= g;
            matrix[b * dimension_ + a] -= g;
        }
    }

    void stampVccs(std::span<double> matrix, const Vccs& v) const noexcept
    {
        auto addEntry = [&](std::size_t rowNode, std::size_t colNode, double val) {
            if (rowNode > 0 && colNode > 0)
                matrix[(rowNode - 1) * dimension_ + (colNode - 1)] += val;
        };
        const double gm = v.transconductanceSiemens;
        addEntry(v.outFromNode, v.ctrlPosNode, gm);
        addEntry(v.outFromNode, v.ctrlNegNode, -gm);
        addEntry(v.outToNode, v.ctrlPosNode, -gm);
        addEntry(v.outToNode, v.ctrlNegNode, gm);
    }

    void stampBranchIncidence(std::span<double> matrix,
                              std::size_t posNode,
                              std::size_t negNode,
                              std::size_t branchIdx) const noexcept
    {
        if (posNode > 0) {
            const std::size_t pIdx = posNode - 1;
            matrix[pIdx * dimension_ + branchIdx] += 1.0;
            matrix[branchIdx * dimension_ + pIdx] += 1.0;
        }
        if (negNode > 0) {
            const std::size_t nIdx = negNode - 1;
            matrix[nIdx * dimension_ + branchIdx] -= 1.0;
            matrix[branchIdx * dimension_ + nIdx] -= 1.0;
        }
    }

    static void stampCurrentSource(std::span<double> rhs,
                                   std::size_t fromNode,
                                   std::size_t toNode,
                                   double currentAmps) noexcept
    {
        if (fromNode > 0)
            rhs[fromNode - 1] -= currentAmps;
        if (toNode > 0)
            rhs[toNode - 1] += currentAmps;
    }

    std::pair<double, double> capacitorCompanion(const Capacitor& c,
                                                 const ReactiveState& state,
                                                 double dt) const noexcept
    {
        if (method_ == IntegrationMethod::Trapezoidal) {
            const double gEq = (2.0 * c.capacitanceFarads) / dt;
            const double iHist = gEq * state.vPrev + state.iPrev;
            return {gEq, iHist};
        }
        const double gEq = c.capacitanceFarads / dt;
        const double iHist = gEq * state.vPrev;
        return {gEq, iHist};
    }

    std::pair<double, double> inductorCompanion(const Inductor& ind,
                                                const ReactiveState& state,
                                                double dt) const noexcept
    {
        if (method_ == IntegrationMethod::Trapezoidal) {
            const double rEq = (2.0 * ind.inductanceHenries) / dt;
            const double vHist = state.vPrev + rEq * state.iPrev;
            return {rEq, vHist};
        }
        const double rEq = ind.inductanceHenries / dt;
        const double vHist = rEq * state.iPrev;
        return {rEq, vHist};
    }

    bool ensureCompanionCache(double dt) noexcept
    {
        if (!std::isfinite(dt) || dt <= 0.0)
            return false;
        if (companionCacheValid_ && !(std::abs(dt - cachedCompanionDt_) > 0.0))
            return true;
        for (std::size_t k = 0; k < capacitors_.size(); ++k) {
            const double gEq = (method_ == IntegrationMethod::Trapezoidal)
                                   ? (2.0 * capacitors_[k].capacitanceFarads) / dt
                                   : capacitors_[k].capacitanceFarads / dt;
            if (!std::isfinite(gEq))
                return false;
            capGEq_[k] = gEq;
        }
        for (std::size_t k = 0; k < inductors_.size(); ++k) {
            const double rEq = (method_ == IntegrationMethod::Trapezoidal)
                                   ? (2.0 * inductors_[k].inductanceHenries) / dt
                                   : inductors_[k].inductanceHenries / dt;
            if (!std::isfinite(rEq))
                return false;
            indREq_[k] = rEq;
        }
        cachedCompanionDt_ = dt;
        companionCacheValid_ = true;
        return true;
    }

    SolveStatus assembleRhsOnly(std::span<double> rhs, bool includeCapacitors, double timeStepSeconds) noexcept
    {
        if (!prepared_ || rhs.size() != dimension_)
            return SolveStatus::InvalidTopology;

        std::fill(rhs.begin(), rhs.end(), 0.0);

        for (const auto& src : currentSources_) {
            if (!std::isfinite(src.currentAmps))
                return SolveStatus::NonFinite;
            stampCurrentSource(rhs, src.fromNode, src.toNode, src.currentAmps);
        }

        for (std::size_t k = 0; k < voltageSources_.size(); ++k) {
            const auto& src = voltageSources_[k];
            if (!std::isfinite(src.voltageVolts))
                return SolveStatus::NonFinite;
            rhs[nodeCount_ + k] += src.voltageVolts;
        }

        if (includeCapacitors) {
            if (!std::isfinite(timeStepSeconds))
                return SolveStatus::NonFinite;
            if (timeStepSeconds <= 0.0)
                return SolveStatus::InvalidTopology;
            if (!ensureCompanionCache(timeStepSeconds))
                return SolveStatus::NonFinite;

            for (std::size_t k = 0; k < capacitors_.size(); ++k) {
                const auto& c = capacitors_[k];
                const double gEq = capGEq_[k];
                const double iHist = (method_ == IntegrationMethod::Trapezoidal)
                                         ? (gEq * capStates_[k].vPrev + capStates_[k].iPrev)
                                         : (gEq * capStates_[k].vPrev);
                if (!std::isfinite(iHist))
                    return SolveStatus::NonFinite;
                stampCurrentSource(rhs, c.nodeB, c.nodeA, iHist);
            }

            const std::size_t indOffset = nodeCount_ + voltageSources_.size();
            for (std::size_t k = 0; k < inductors_.size(); ++k) {
                const double rEq = indREq_[k];
                const double vHist = (method_ == IntegrationMethod::Trapezoidal)
                                         ? (indStates_[k].vPrev + rEq * indStates_[k].iPrev)
                                         : (rEq * indStates_[k].iPrev);
                if (!std::isfinite(vHist))
                    return SolveStatus::NonFinite;
                rhs[indOffset + k] -= vHist;
            }
        }

        return SolveStatus::Ok;
    }

    bool probeNonlinearPorts() noexcept
    {
        if (dimension_ == 0)
            return false;
        std::fill(nlMask_.begin(), nlMask_.end(), 0);
        nlIndices_.clear();

        const std::span<const double> xSpan(trial_);
        const std::span<double> fSpan(residual_);
        const std::span<double> jSpan(matrix_);

        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 0) {
                std::fill(trial_.begin(), trial_.end(), 0.0);
            } else {
                for (std::size_t i = 0; i < dimension_; ++i)
                    trial_[i] = 0.73 + 0.11 * static_cast<double>(i + 1);
            }
            std::fill(residual_.begin(), residual_.end(), 0.0);
            std::fill(matrix_.begin(), matrix_.end(), 0.0);

            for (const auto& stamp : nonlinearStamps_) {
                if (stamp.evaluate == nullptr || !stamp.evaluate(stamp.context, xSpan, fSpan, jSpan)) {
                    nlIndices_.clear();
                    return false;
                }
            }

            for (std::size_t r = 0; r < dimension_; ++r) {
                const double fVal = residual_[r];
                if (!std::isfinite(fVal)) {
                    nlIndices_.clear();
                    return false;
                }
                if (std::abs(fVal) > 0.0)
                    nlMask_[r] = 1;
                const std::size_t rowOffset = r * dimension_;
                for (std::size_t c = 0; c < dimension_; ++c) {
                    const double jVal = matrix_[rowOffset + c];
                    if (!std::isfinite(jVal)) {
                        nlIndices_.clear();
                        return false;
                    }
                    if (std::abs(jVal) > 0.0) {
                        nlMask_[r] = 1;
                        nlMask_[c] = 1;
                    }
                }
            }
        }

        for (std::size_t i = 0; i < dimension_; ++i) {
            if (nlMask_[i] != 0)
                nlIndices_.push_back(i);
        }
        return true;
    }

    bool luSolve(std::span<double> rhsWork, std::span<double> solOut) const noexcept
    {
        const std::size_t n = dimension_;
        for (std::size_t k = 0; k < n; ++k) {
            const double pivRhs = rhsWork[luPivots_[k]];
            if (std::abs(pivRhs) <= 0.0)
                continue;
            for (std::size_t i = k + 1; i < n; ++i) {
                const std::size_t row = luPivots_[i];
                rhsWork[row] -= luMatrix_[row * n + k] * pivRhs;
            }
        }
        for (std::size_t idx = n; idx-- > 0;) {
            const std::size_t row = luPivots_[idx];
            double sum = rhsWork[row];
            for (std::size_t m = idx + 1; m < n; ++m)
                sum -= luMatrix_[row * n + m] * solOut[m];
            const double xi = sum / luMatrix_[row * n + idx];
            if (!std::isfinite(xi))
                return false;
            solOut[idx] = xi;
        }
        return true;
    }

    bool rebuildWoodburyInverse(std::size_t kCount) noexcept
    {
        const std::size_t n = dimension_;
        if (kCount == 0 || kCount >= n || kCount > kMaxWoodburyPorts ||
            gSS_.size() < kCount * kCount) {
            return false;
        }

        std::copy(baseMatrix_.begin(), baseMatrix_.end(), luMatrix_.begin());

        for (std::size_t i = 0; i < n; ++i) {
            luPivots_[i] = i;
            double maxAbs = 0.0;
            const std::size_t rowOffset = i * n;
            for (std::size_t j = 0; j < n; ++j) {
                const double val = luMatrix_[rowOffset + j];
                if (!std::isfinite(val))
                    return false;
                maxAbs = std::max(maxAbs, std::abs(val));
            }
            if (std::abs(maxAbs) <= 0.0)
                return false;
            luRowScale_[i] = maxAbs;
        }

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t bestPos = k;
            double bestRatio = -1.0;
            for (std::size_t i = k; i < n; ++i) {
                const std::size_t row = luPivots_[i];
                const double val = luMatrix_[row * n + k];
                if (!std::isfinite(val))
                    return false;
                const double ratio = std::abs(val) / luRowScale_[row];
                if (ratio > bestRatio) {
                    bestRatio = ratio;
                    bestPos = i;
                }
            }

            const std::size_t pivRow = luPivots_[bestPos];
            const double pivVal = luMatrix_[pivRow * n + k];
            if (!std::isfinite(pivVal) || std::abs(pivVal) <= kSingularRelTol * luRowScale_[pivRow])
                return false;

            std::swap(luPivots_[k], luPivots_[bestPos]);

            for (std::size_t i = k + 1; i < n; ++i) {
                const std::size_t row = luPivots_[i];
                const double entry = luMatrix_[row * n + k];
                if (std::abs(entry) <= 0.0) {
                    luMatrix_[row * n + k] = 0.0;
                    continue;
                }
                const double factor = entry / pivVal;
                if (!std::isfinite(factor))
                    return false;
                luMatrix_[row * n + k] = factor;
                for (std::size_t j = k + 1; j < n; ++j) {
                    const double updated = luMatrix_[row * n + j] - factor * luMatrix_[pivRow * n + j];
                    if (!std::isfinite(updated))
                        return false;
                    luMatrix_[row * n + j] = updated;
                }
            }
        }

        for (std::size_t j = 0; j < n; ++j) {
            std::fill_n(effRhs_.begin(), n, 0.0);
            effRhs_[j] = 1.0;
            std::span<double> colOut(&gFullT_[j * n], n);
            if (!luSolve(effRhs_, colOut))
                return false;
        }

        for (std::size_t r = 0; r < kCount; ++r) {
            const std::size_t sr = nlIndices_[r];
            std::copy_n(&gFullT_[sr * n], n, &gST_[r * n]);
            for (std::size_t c = 0; c < kCount; ++c) {
                const std::size_t sc = nlIndices_[c];
                const double val = gFullT_[sc * n + sr];
                gSS_[r * kCount + c] = val;
                gSST_[c * kCount + r] = val;
            }
        }

        // Precompute differential capacitor response columns (A_lin^{-1} * (e_{nodeA-1} - e_{nodeB-1}))
        // via direct LU solve to eliminate common-mode cancellation across floating coupling capacitors.
        for (std::size_t k = 0; k < capacitors_.size(); ++k) {
            const auto& cap = capacitors_[k];
            double* capCol = &gCapT_[k * n];
            if (cap.nodeA > 0 && cap.nodeB > 0) {
                std::fill_n(effRhs_.begin(), n, 0.0);
                effRhs_[cap.nodeA - 1] = 1.0;
                effRhs_[cap.nodeB - 1] = -1.0;
                if (!luSolve(effRhs_, std::span<double>(capCol, n)))
                    return false;
            } else if (cap.nodeA > 0) {
                std::copy_n(&gFullT_[(cap.nodeA - 1) * n], n, capCol);
            } else if (cap.nodeB > 0) {
                const double* srcCol = &gFullT_[(cap.nodeB - 1) * n];
                for (std::size_t i = 0; i < n; ++i)
                    capCol[i] = -srcCol[i];
            } else {
                std::fill_n(capCol, n, 0.0);
            }
        }

        std::fill(residual_.begin(), residual_.end(), 0.0);
        std::fill(matrix_.begin(), matrix_.end(), 0.0);
        return true;
    }

    SolveStatus solveSystem(bool includeCapacitors, double timeStepSeconds) noexcept
    {
        if (!prepared_) {
            lastIterations_ = 0;
            lastStatus_ = SolveStatus::InvalidTopology;
            return lastStatus_;
        }

        if (nonlinearStamps_.empty()) {
            woodburyActive_ = false;
            const SolveStatus stampStatus = assembleLinearSystem(matrix_, rhs_, includeCapacitors, timeStepSeconds);
            if (stampStatus != SolveStatus::Ok) {
                lastIterations_ = 0;
                lastStatus_ = stampStatus;
                return lastStatus_;
            }

            const SolveStatus solveStatus = solveDenseSystem(matrix_, rhs_, candidate_, pivots_, rowScale_);
            if (solveStatus != SolveStatus::Ok) {
                lastIterations_ = 0;
                lastStatus_ = solveStatus;
                return lastStatus_;
            }

            if (!commitCandidate(candidate_, includeCapacitors, timeStepSeconds)) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }

            lastIterations_ = 1;
            lastStatus_ = SolveStatus::Ok;
            return lastStatus_;
        }

        return solveNonlinearSystem(includeCapacitors, timeStepSeconds);
    }

    SolveStatus solveNonlinearSystem(bool includeCapacitors, double timeStepSeconds) noexcept
    {
        if (!std::isfinite(newtonConfig_.residualAbsTol) ||
            !std::isfinite(newtonConfig_.updateAbsTol) ||
            !std::isfinite(newtonConfig_.maxVoltageStep)) {
            lastIterations_ = 0;
            lastStatus_ = SolveStatus::NonFinite;
            return lastStatus_;
        }
        if (newtonConfig_.residualAbsTol < 0.0 ||
            newtonConfig_.updateAbsTol < 0.0 ||
            newtonConfig_.maxVoltageStep <= 0.0) {
            lastIterations_ = 0;
            lastStatus_ = SolveStatus::InvalidTopology;
            return lastStatus_;
        }
        if (includeCapacitors) {
            if (!std::isfinite(timeStepSeconds)) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (timeStepSeconds <= 0.0) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::InvalidTopology;
                return lastStatus_;
            }
        }

        if (!nlProbed_)
            nlProbed_ = probeNonlinearPorts();

        const bool dtChanged = includeCapacitors &&
                               (!linearCacheValid_ || !cachedIncludeCapacitors_ ||
                                std::abs(timeStepSeconds - cachedTimeStepSeconds_) > 0.0);
        const bool needMatrixRebuild = !linearCacheValid_ || linearMatrixDirty_ ||
                                       (includeCapacitors != cachedIncludeCapacitors_) || dtChanged;

        if (needMatrixRebuild) {
            const SolveStatus baseStatus =
                assembleLinearSystem(baseMatrix_, baseRhs_, includeCapacitors, timeStepSeconds);
            if (baseStatus != SolveStatus::Ok) {
                lastIterations_ = 0;
                lastStatus_ = baseStatus;
                return lastStatus_;
            }
            if (includeCapacitors && !ensureCompanionCache(timeStepSeconds)) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }

            linearMatrixDirty_ = false;
            cachedIncludeCapacitors_ = includeCapacitors;
            if (includeCapacitors)
                cachedTimeStepSeconds_ = timeStepSeconds;
            linearCacheValid_ = true;

            const std::size_t kCount = nlIndices_.size();
            if (nlProbed_ && kCount > 0 && kCount < dimension_ && kCount <= kMaxWoodburyPorts)
                woodburyValid_ = rebuildWoodburyInverse(kCount);
            else
                woodburyValid_ = false;
        } else if (!woodburyValid_) {
            const SolveStatus rhsStatus = assembleRhsOnly(baseRhs_, includeCapacitors, timeStepSeconds);
            if (rhsStatus != SolveStatus::Ok) {
                lastIterations_ = 0;
                lastStatus_ = rhsStatus;
                return lastStatus_;
            }
        }

        if (woodburyValid_) {
            woodburyActive_ = true;
            // The full preamp, FX loop, and power amp each use twelve nonlinear ports.
            if (nlIndices_.size() == 12)
                return solveNonlinearWoodbury<12>(includeCapacitors, timeStepSeconds);
            return solveNonlinearWoodbury(includeCapacitors, timeStepSeconds);
        }

        woodburyActive_ = false;
        return solveNonlinearFull(includeCapacitors, timeStepSeconds);
    }

    static SolveStatus solveSmallDenseSystem(std::span<double> matrixSpan,
                                             std::span<double> rhsSpan,
                                             std::span<double> solutionSpan,
                                             std::span<std::size_t> /*pivots*/,
                                             std::span<double> /*rowScale*/) noexcept
    {
        const std::size_t n = rhsSpan.size();
        double* __restrict__ matrix = matrixSpan.data();
        double* __restrict__ rhs = rhsSpan.data();
        double* __restrict__ solution = solutionSpan.data();

        for (std::size_t k = 0; k < n; ++k) {
            std::size_t bestRow = k;
            double bestVal = std::abs(matrix[k * n + k]);
            for (std::size_t i = k + 1; i < n; ++i) {
                const double v = std::abs(matrix[i * n + k]);
                if (v > bestVal) {
                    bestVal = v;
                    bestRow = i;
                }
            }
            if (!std::isfinite(bestVal))
                return SolveStatus::NonFinite;
            if (!(bestVal > kSingularRelTol))
                return SolveStatus::Singular;

            if (bestRow != k) {
                double* __restrict__ rowK = &matrix[k * n];
                double* __restrict__ rowB = &matrix[bestRow * n];
                for (std::size_t j = k; j < n; ++j)
                    std::swap(rowK[j], rowB[j]);
                std::swap(rhs[k], rhs[bestRow]);
            }

            double* __restrict__ pivRowPtr = &matrix[k * n];
            const double invPiv = 1.0 / pivRowPtr[k];
            pivRowPtr[k] = invPiv;
            const double pivRhs = rhs[k];
            for (std::size_t i = k + 1; i < n; ++i) {
                double* __restrict__ rowPtr = &matrix[i * n];
                const double entry = rowPtr[k];
                if (std::abs(entry) <= 0.0)
                    continue;
                const double factor = entry * invPiv;
                for (std::size_t j = k + 1; j < n; ++j)
                    rowPtr[j] -= factor * pivRowPtr[j];
                rhs[i] -= factor * pivRhs;
            }
        }

        for (std::size_t idx = n; idx-- > 0;) {
            const double* __restrict__ rowPtr = &matrix[idx * n];
            double sum = rhs[idx];
            for (std::size_t j = idx + 1; j < n; ++j)
                sum -= rowPtr[j] * solution[j];
            const double xi = sum * rowPtr[idx];
            if (!std::isfinite(xi))
                return SolveStatus::NonFinite;
            solution[idx] = xi;
        }
        return SolveStatus::Ok;
    }

    template <std::size_t FixedPorts = 0>
    SolveStatus solveNonlinearWoodbury(bool includeCapacitors, double timeStepSeconds) noexcept
    {
        const std::size_t n = dimension_;
        const std::size_t kCount = FixedPorts > 0 ? FixedPorts : nlIndices_.size();

        if (includeCapacitors && !ensureCompanionCache(timeStepSeconds)) {
            lastIterations_ = 0;
            lastStatus_ = SolveStatus::NonFinite;
            return lastStatus_;
        }

        // Compute the linear response once for both Newton and full-state reconstruction.
        std::fill(candidate_.begin(), candidate_.end(), 0.0);
        for (const auto& src : currentSources_) {
            const double val = src.currentAmps;
            if (!std::isfinite(val)) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (std::abs(val) > 0.0) {
                if (src.fromNode > 0) {
                    const double* __restrict__ col = &gFullT_[(src.fromNode - 1) * n];
                    for (std::size_t i = 0; i < n; ++i)
                        candidate_[i] -= val * col[i];
                }
                if (src.toNode > 0) {
                    const double* __restrict__ col = &gFullT_[(src.toNode - 1) * n];
                    for (std::size_t i = 0; i < n; ++i)
                        candidate_[i] += val * col[i];
                }
            }
        }
        for (std::size_t k = 0; k < voltageSources_.size(); ++k) {
            const double val = voltageSources_[k].voltageVolts;
            if (!std::isfinite(val)) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            if (std::abs(val) > 0.0) {
                const double* __restrict__ col = &gFullT_[(nodeCount_ + k) * n];
                for (std::size_t i = 0; i < n; ++i)
                    candidate_[i] += val * col[i];
            }
        }
        if (includeCapacitors) {
            for (std::size_t k = 0; k < capacitors_.size(); ++k) {
                const double gEq = capGEq_[k];
                const double iHist = (method_ == IntegrationMethod::Trapezoidal)
                                         ? (gEq * capStates_[k].vPrev + capStates_[k].iPrev)
                                         : (gEq * capStates_[k].vPrev);
                if (!std::isfinite(iHist)) {
                    lastIterations_ = 0;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                capIHist_[k] = iHist;
                if (std::abs(iHist) > 0.0) {
                    const double* __restrict__ col = &gCapT_[k * n];
                    for (std::size_t i = 0; i < n; ++i)
                        candidate_[i] += iHist * col[i];
                }
            }
            const std::size_t indOffset = nodeCount_ + voltageSources_.size();
            for (std::size_t k = 0; k < inductors_.size(); ++k) {
                const double rEq = indREq_[k];
                const double vHist = (method_ == IntegrationMethod::Trapezoidal)
                                         ? (indStates_[k].vPrev + rEq * indStates_[k].iPrev)
                                         : (rEq * indStates_[k].iPrev);
                if (!std::isfinite(vHist)) {
                    lastIterations_ = 0;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                if (std::abs(vHist) > 0.0) {
                    const double* __restrict__ col = &gFullT_[(indOffset + k) * n];
                    for (std::size_t i = 0; i < n; ++i)
                        candidate_[i] -= vHist * col[i];
                }
            }
        }

        for (std::size_t r = 0; r < kCount; ++r) {
            xLinS_[r] = candidate_[nlIndices_[r]];
            if (!std::isfinite(xLinS_[r])) {
                lastIterations_ = 0;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            xS_[r] = solution_[nlIndices_[r]];
        }

        std::array<double, kMaxWoodburyPorts> checkpointX;
        std::array<double, kMaxWoodburyPorts> checkpointY;
        std::size_t checkpointAt = 7;
        double checkpointStep = 0.0;
        bool checkpointYValid = false;
        bool haveCheckpoint = false;
        const bool detectCycles = includeCapacitors && newtonConfig_.detectRepeatedTransientStates;

        bool ySValid = false;
        double lastStepInfS = 0.0;
        const std::span<const double> xSpan(trial_);
        const std::span<double> fSpan(residual_);
        const std::span<double> jSpan(matrix_);

        auto clearTouched = [&]() noexcept {
            residual_[0] = 0.0;
            matrix_[0] = 0.0;
            for (std::size_t r = 0; r < kCount; ++r) {
                const std::size_t sr = nlIndices_[r];
                residual_[sr] = 0.0;
                double* rowPtr = &matrix_[sr * n];
                for (std::size_t c = 0; c < kCount; ++c)
                    rowPtr[nlIndices_[c]] = 0.0;
            }
        };

        auto reconstructAndCommit = [&](std::size_t iterCount) noexcept -> SolveStatus {
            for (std::size_t r = 0; r < kCount; ++r) {
                const double yr = yS_[r];
                if (std::abs(yr) > 0.0) {
                    const double* __restrict__ col = &gST_[r * n];
                    for (std::size_t i = 0; i < n; ++i)
                        candidate_[i] -= yr * col[i];
                }
            }

            if (!commitWoodburyCandidate(includeCapacitors)) {
                lastIterations_ = iterCount;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }
            lastIterations_ = iterCount;
            lastStatus_ = SolveStatus::Ok;
            return lastStatus_;
        };

        for (std::size_t iter = 0; iter < newtonConfig_.maxIterations; ++iter) {
            if (iter == 0)
                std::copy(solution_.begin(), solution_.end(), trial_.begin());
            for (std::size_t r = 0; r < kCount; ++r)
                trial_[nlIndices_[r]] = xS_[r];

            for (const auto& stamp : nonlinearStamps_) {
                if (stamp.evaluate == nullptr) {
                    clearTouched();
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::InvalidTopology;
                    return lastStatus_;
                }
                if (!stamp.evaluate(stamp.context, xSpan, fSpan, jSpan)) {
                    clearTouched();
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
            }

            if (!std::isfinite(residual_[0]) || !std::isfinite(matrix_[0])) {
                clearTouched();
                lastIterations_ = iter + 1;
                lastStatus_ = SolveStatus::NonFinite;
                return lastStatus_;
            }

            for (std::size_t r = 0; r < kCount; ++r) {
                const std::size_t sr = nlIndices_[r];
                const double fVal = residual_[sr];
                residual_[sr] = 0.0;
                if (!std::isfinite(fVal)) {
                    clearTouched();
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                fS_[r] = fVal;
            }

            if (ySValid && lastStepInfS <= newtonConfig_.updateAbsTol) {
                double postResidualInf = 0.0;
                for (std::size_t r = 0; r < kCount; ++r)
                    postResidualInf = std::max(postResidualInf, std::abs(fS_[r] - yS_[r]));
                if (postResidualInf <= newtonConfig_.residualAbsTol) {
                    clearTouched();
                    std::copy_n(fS_.data(), kCount, yS_.data());
                    return reconstructAndCommit(iter + 1);
                }
            }

            for (std::size_t r = 0; r < kCount; ++r) {
                const std::size_t sr = nlIndices_[r];
                double* rowPtr = &matrix_[sr * n];
                double* jRow = &jS_[r * kCount];
                for (std::size_t c = 0; c < kCount; ++c) {
                    const std::size_t sc = nlIndices_[c];
                    const double jVal = rowPtr[sc];
                    rowPtr[sc] = 0.0;
                    if (!std::isfinite(jVal)) {
                        clearTouched();
                        lastIterations_ = iter + 1;
                        lastStatus_ = SolveStatus::NonFinite;
                        return lastStatus_;
                    }
                    jRow[c] = jVal;
                }
            }
            residual_[0] = 0.0;
            matrix_[0] = 0.0;

            // Build wMat^T = I_K + J_S^T * G_SS^T skipping zero J_S entries, then transpose into wMat_.
            double* __restrict__ wMatT = luMatrix_.data();
            std::fill_n(wMatT, kCount * kCount, 0.0);
            for (std::size_t c = 0; c < kCount; ++c)
                wMatT[c * kCount + c] = 1.0;

            for (std::size_t r = 0; r < kCount; ++r) {
                const double* __restrict__ gRow = &gSS_[r * kCount];
                double gDotF = 0.0;
                for (std::size_t m = 0; m < kCount; ++m)
                    gDotF += gRow[m] * fS_[m];
                wRhs_[r] = (xLinS_[r] - xS_[r]) - gDotF;
            }
            for (std::size_t m = 0; m < kCount; ++m) {
                const double* __restrict__ gCol = &gSST_[m * kCount];
                const double* __restrict__ jRow = &jS_[m * kCount];
                for (std::size_t c = 0; c < kCount; ++c) {
                    const double jmc = jRow[c];
                    if (std::abs(jmc) > 0.0) {
                        double* __restrict__ wCol = &wMatT[c * kCount];
                        for (std::size_t r = 0; r < kCount; ++r)
                            wCol[r] += gCol[r] * jmc;
                    }
                }
            }
            for (std::size_t r = 0; r < kCount; ++r) {
                double* __restrict__ wRow = &wMat_[r * kCount];
                for (std::size_t c = 0; c < kCount; ++c)
                    wRow[c] = wMatT[c * kCount + r];
            }

            const SolveStatus wStatus = solveSmallDenseSystem(
                std::span<double>(wMat_.data(), kCount * kCount),
                std::span<double>(wRhs_.data(), kCount),
                std::span<double>(deltaS_.data(), kCount),
                std::span<std::size_t>(wPivots_.data(), kCount),
                std::span<double>(wRowScale_.data(), kCount));
            if (wStatus != SolveStatus::Ok) {
                lastIterations_ = iter + 1;
                lastStatus_ = wStatus;
                return lastStatus_;
            }

            double maxNodeDelta = 0.0;
            for (std::size_t r = 0; r < kCount; ++r) {
                if (nlIndices_[r] < nodeCount_)
                    maxNodeDelta = std::max(maxNodeDelta, std::abs(deltaS_[r]));
            }
            const double scale = (maxNodeDelta > newtonConfig_.maxVoltageStep)
                                       ? (newtonConfig_.maxVoltageStep / maxNodeDelta)
                                       : 1.0;

            double stepInfS = 0.0;
            for (std::size_t r = 0; r < kCount; ++r) {
                const double stepVal = scale * deltaS_[r];
                if (!std::isfinite(stepVal)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                stepInfS = std::max(stepInfS, std::abs(stepVal));
            }

            double residualInf = 0.0;
            if (ySValid) {
                for (std::size_t r = 0; r < kCount; ++r)
                    residualInf = std::max(residualInf, std::abs(fS_[r] - yS_[r]));
            } else if (!(scale < 1.0) && stepInfS <= newtonConfig_.updateAbsTol) {
                const SolveStatus rhsStatus = assembleRhsOnly(baseRhs_, includeCapacitors, timeStepSeconds);
                if (rhsStatus != SolveStatus::Ok) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = rhsStatus;
                    return lastStatus_;
                }
                for (std::size_t r = 0; r < kCount; ++r)
                    residual_[nlIndices_[r]] = fS_[r];
                for (std::size_t r = 0; r < n; ++r) {
                    double sum = residual_[r] - baseRhs_[r];
                    const std::size_t rowOffset = r * n;
                    for (std::size_t c = 0; c < n; ++c)
                        sum += baseMatrix_[rowOffset + c] * trial_[c];
                    if (!std::isfinite(sum)) {
                        for (std::size_t r2 = 0; r2 < kCount; ++r2)
                            residual_[nlIndices_[r2]] = 0.0;
                        lastIterations_ = iter + 1;
                        lastStatus_ = SolveStatus::NonFinite;
                        return lastStatus_;
                    }
                    residualInf = std::max(residualInf, std::abs(sum));
                }
                for (std::size_t r = 0; r < kCount; ++r)
                    residual_[nlIndices_[r]] = 0.0;
            }

            const bool converged =
                (ySValid || (!(scale < 1.0) && stepInfS <= newtonConfig_.updateAbsTol)) &&
                (residualInf <= newtonConfig_.residualAbsTol) &&
                !(scale < 1.0) &&
                (stepInfS <= newtonConfig_.updateAbsTol);

            if (!(scale < 1.0)) {
                for (std::size_t r = 0; r < kCount; ++r) {
                    double jDelta = 0.0;
                    const double* jRow = &jS_[r * kCount];
                    for (std::size_t c = 0; c < kCount; ++c)
                        jDelta += jRow[c] * deltaS_[c];
                    const double yNext = fS_[r] + jDelta;
                    if (!std::isfinite(yNext)) {
                        lastIterations_ = iter + 1;
                        lastStatus_ = SolveStatus::NonFinite;
                        return lastStatus_;
                    }
                    yS_[r] = yNext;
                }
                ySValid = true;
                if (!converged) {
                    for (std::size_t r = 0; r < kCount; ++r) {
                        double gDotY = 0.0;
                        const double* gRow = &gSS_[r * kCount];
                        for (std::size_t m = 0; m < kCount; ++m)
                            gDotY += gRow[m] * yS_[m];
                        const double nextX = xLinS_[r] - gDotY;
                        if (!std::isfinite(nextX)) {
                            lastIterations_ = iter + 1;
                            lastStatus_ = SolveStatus::NonFinite;
                            return lastStatus_;
                        }
                        xS_[r] = nextX;
                    }
                }
            } else {
                if (ySValid) {
                    for (std::size_t r = 0; r < kCount; ++r) {
                        double jDelta = 0.0;
                        const double* jRow = &jS_[r * kCount];
                        for (std::size_t c = 0; c < kCount; ++c)
                            jDelta += jRow[c] * deltaS_[c];
                        const double yTarget = fS_[r] + jDelta;
                        const double yNext = yS_[r] + scale * (yTarget - yS_[r]);
                        if (!std::isfinite(yNext)) {
                            lastIterations_ = iter + 1;
                            lastStatus_ = SolveStatus::NonFinite;
                            return lastStatus_;
                        }
                        yS_[r] = yNext;
                    }
                }
                for (std::size_t r = 0; r < kCount; ++r) {
                    const double nextX = xS_[r] + scale * deltaS_[r];
                    if (!std::isfinite(nextX)) {
                        lastIterations_ = iter + 1;
                        lastStatus_ = SolveStatus::NonFinite;
                        return lastStatus_;
                    }
                    xS_[r] = nextX;
                }
            }

            lastStepInfS = !(scale < 1.0) ? stepInfS : (newtonConfig_.updateAbsTol + 1.0);

            if (converged)
                return reconstructAndCommit(iter + 1);

            // An exact recurrence can only repeat; let the stage retry with a smaller step.
            if (iter >= 7 && detectCycles) {
                const auto bytes = kCount * sizeof(double);
                if (haveCheckpoint && checkpointYValid == ySValid &&
                    std::memcmp(&checkpointStep, &lastStepInfS, sizeof(double)) == 0 &&
                    std::memcmp(checkpointX.data(), xS_.data(), bytes) == 0 &&
                    (!ySValid || std::memcmp(checkpointY.data(), yS_.data(), bytes) == 0)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::ConvergenceFailed;
                    return lastStatus_;
                }
                if (iter == checkpointAt) {
                    std::copy_n(xS_.data(), kCount, checkpointX.data());
                    if (ySValid)
                        std::copy_n(yS_.data(), kCount, checkpointY.data());
                    checkpointYValid = ySValid;
                    checkpointStep = lastStepInfS;
                    haveCheckpoint = true;
                    checkpointAt = 2 * checkpointAt + 1;
                }
            }
        }

        lastIterations_ = newtonConfig_.maxIterations;
        lastStatus_ = SolveStatus::ConvergenceFailed;
        return lastStatus_;
    }

    SolveStatus solveNonlinearFull(bool includeCapacitors, double timeStepSeconds) noexcept
    {
        std::copy(solution_.begin(), solution_.end(), trial_.begin());

        const std::span<const double> xSpan(trial_);
        const std::span<double> fSpan(residual_);
        const std::span<double> jSpan(matrix_);

        for (std::size_t iter = 0; iter < newtonConfig_.maxIterations; ++iter) {
            std::copy(baseMatrix_.begin(), baseMatrix_.end(), matrix_.begin());
            for (std::size_t r = 0; r < dimension_; ++r) {
                double sum = -baseRhs_[r];
                const std::size_t rowOffset = r * dimension_;
                for (std::size_t c = 0; c < dimension_; ++c)
                    sum += baseMatrix_[rowOffset + c] * trial_[c];
                residual_[r] = sum;
            }

            for (const auto& stamp : nonlinearStamps_) {
                if (stamp.evaluate == nullptr) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::InvalidTopology;
                    return lastStatus_;
                }
                if (!stamp.evaluate(stamp.context, xSpan, fSpan, jSpan)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
            }

            double residualInf = 0.0;
            for (const double fVal : residual_) {
                if (!std::isfinite(fVal)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                residualInf = std::max(residualInf, std::abs(fVal));
            }
            for (const double jVal : matrix_) {
                if (!std::isfinite(jVal)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
            }

            for (std::size_t i = 0; i < dimension_; ++i)
                rhs_[i] = -residual_[i];

            const SolveStatus linStatus = solveDenseSystem(matrix_, rhs_, delta_, pivots_, rowScale_);
            if (linStatus != SolveStatus::Ok) {
                lastIterations_ = iter + 1;
                lastStatus_ = linStatus;
                return lastStatus_;
            }

            double maxNodeDelta = 0.0;
            for (std::size_t i = 0; i < nodeCount_; ++i)
                maxNodeDelta = std::max(maxNodeDelta, std::abs(delta_[i]));

            const double scale = (maxNodeDelta > newtonConfig_.maxVoltageStep)
                                       ? (newtonConfig_.maxVoltageStep / maxNodeDelta)
                                       : 1.0;

            double stepInf = 0.0;
            for (std::size_t i = 0; i < dimension_; ++i) {
                const double stepVal = scale * delta_[i];
                const double nextVal = trial_[i] + stepVal;
                if (!std::isfinite(stepVal) || !std::isfinite(nextVal)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                stepInf = std::max(stepInf, std::abs(stepVal));
                trial_[i] = nextVal;
            }

            if (residualInf <= newtonConfig_.residualAbsTol &&
                !(scale < 1.0) &&
                stepInf <= newtonConfig_.updateAbsTol) {
                if (!commitCandidate(trial_, includeCapacitors, timeStepSeconds)) {
                    lastIterations_ = iter + 1;
                    lastStatus_ = SolveStatus::NonFinite;
                    return lastStatus_;
                }
                lastIterations_ = iter + 1;
                lastStatus_ = SolveStatus::Ok;
                return lastStatus_;
            }
        }

        lastIterations_ = newtonConfig_.maxIterations;
        lastStatus_ = SolveStatus::ConvergenceFailed;
        return lastStatus_;
    }

    bool commitWoodburyCandidate(bool includeCapacitors) noexcept
    {
        for (const double v : candidate_) {
            if (!std::isfinite(v))
                return false;
        }
        std::copy(candidate_.begin(), candidate_.end(), solution_.begin());
        if (includeCapacitors) {
            for (std::size_t k = 0; k < capacitors_.size(); ++k) {
                const auto& c = capacitors_[k];
                const double vNow = readNodeVoltage(solution_, c.nodeA) - readNodeVoltage(solution_, c.nodeB);
                capStates_[k].iPrev = capGEq_[k] * vNow - capIHist_[k];
                capStates_[k].vPrev = vNow;
            }
        } else {
            for (std::size_t k = 0; k < capacitors_.size(); ++k) {
                const auto& c = capacitors_[k];
                capStates_[k].iPrev = 0.0;
                capStates_[k].vPrev = readNodeVoltage(solution_, c.nodeA) - readNodeVoltage(solution_, c.nodeB);
            }
        }
        const std::size_t indOffset = nodeCount_ + voltageSources_.size();
        for (std::size_t k = 0; k < inductors_.size(); ++k) {
            const auto& ind = inductors_[k];
            indStates_[k].vPrev = readNodeVoltage(solution_, ind.nodeA) - readNodeVoltage(solution_, ind.nodeB);
            indStates_[k].iPrev = solution_[indOffset + k];
        }
        return true;
    }

    // Validate updated capacitor and inductor states before committing so failed solves leave output and history intact.
    bool commitCandidate(std::span<const double> nextSolution,
                         bool includeCapacitors,
                         double timeStepSeconds) noexcept
    {
        if (includeCapacitors && !ensureCompanionCache(timeStepSeconds))
            return false;

        for (std::size_t k = 0; k < capacitors_.size(); ++k) {
            const auto& c = capacitors_[k];
            const double vNow = readNodeVoltage(nextSolution, c.nodeA) - readNodeVoltage(nextSolution, c.nodeB);
            if (!std::isfinite(vNow))
                return false;
            if (includeCapacitors) {
                const double gEq = capGEq_[k];
                const double iHist = (method_ == IntegrationMethod::Trapezoidal)
                                         ? (gEq * capStates_[k].vPrev + capStates_[k].iPrev)
                                         : (gEq * capStates_[k].vPrev);
                const double iNow = gEq * vNow - iHist;
                if (!std::isfinite(iNow))
                    return false;
            }
        }
        const std::size_t indOffset = nodeCount_ + voltageSources_.size();
        for (std::size_t k = 0; k < inductors_.size(); ++k) {
            const auto& ind = inductors_[k];
            const double vNow = readNodeVoltage(nextSolution, ind.nodeA) - readNodeVoltage(nextSolution, ind.nodeB);
            const double iNow = nextSolution[indOffset + k];
            if (!std::isfinite(vNow) || !std::isfinite(iNow))
                return false;
        }

        std::copy(nextSolution.begin(), nextSolution.end(), solution_.begin());
        for (std::size_t k = 0; k < capacitors_.size(); ++k) {
            const auto& c = capacitors_[k];
            const double vNow = readNodeVoltage(solution_, c.nodeA) - readNodeVoltage(solution_, c.nodeB);
            if (includeCapacitors) {
                const double gEq = capGEq_[k];
                const double iHist = (method_ == IntegrationMethod::Trapezoidal)
                                         ? (gEq * capStates_[k].vPrev + capStates_[k].iPrev)
                                         : (gEq * capStates_[k].vPrev);
                capStates_[k].iPrev = gEq * vNow - iHist;
            } else {
                capStates_[k].iPrev = 0.0;
            }
            capStates_[k].vPrev = vNow;
        }
        for (std::size_t k = 0; k < inductors_.size(); ++k) {
            const auto& ind = inductors_[k];
            indStates_[k].vPrev = readNodeVoltage(solution_, ind.nodeA) - readNodeVoltage(solution_, ind.nodeB);
            indStates_[k].iPrev = solution_[indOffset + k];
        }
        return true;
    }

    std::vector<Resistor> resistors_;
    std::vector<Capacitor> capacitors_;
    std::vector<Inductor> inductors_;
    std::vector<VoltageSource> voltageSources_;
    std::vector<CurrentSource> currentSources_;
    std::vector<Vccs> vccses_;
    std::vector<NonlinearStamp> nonlinearStamps_;

    std::vector<double> matrix_;
    std::vector<double> rhs_;
    std::vector<double> baseMatrix_;
    std::vector<double> baseRhs_;
    std::vector<double> residual_;
    std::vector<double> delta_;
    std::vector<double> trial_;
    std::vector<double> candidate_;
    std::vector<double> solution_;
    std::vector<std::size_t> pivots_;
    std::vector<double> rowScale_;
    std::vector<ReactiveState> capStates_;
    std::vector<ReactiveState> indStates_;
    std::vector<double> capGEq_;
    std::vector<double> indREq_;

    std::vector<std::uint8_t> nlMask_;
    std::vector<std::size_t> nlIndices_;
    std::vector<double> luMatrix_;
    std::vector<std::size_t> luPivots_;
    std::vector<double> luRowScale_;
    std::vector<double> gFullT_;
    std::vector<double> gST_;
    std::vector<double> gCapT_;
    std::vector<double> capIHist_;
    std::vector<double> gSS_;
    std::vector<double> gSST_;
    std::vector<double> xLinS_;
    std::vector<double> xS_;
    std::vector<double> fS_;
    std::vector<double> yS_;
    std::vector<double> jS_;
    std::vector<double> wMat_;
    std::vector<double> wRhs_;
    std::vector<double> deltaS_;
    std::vector<std::size_t> wPivots_;
    std::vector<double> wRowScale_;
    std::vector<double> effRhs_;

    std::size_t nodeCount_ = 0;
    std::size_t dimension_ = 0;
    double timeStepSeconds_ = 0.0;
    double cachedTimeStepSeconds_ = 0.0;
    double cachedCompanionDt_ = 0.0;
    IntegrationMethod method_ = IntegrationMethod::Trapezoidal;
    NewtonConfig newtonConfig_{};
    std::size_t lastIterations_ = 0;
    bool prepared_ = false;
    bool nlProbed_ = false;
    bool linearMatrixDirty_ = true;
    bool linearCacheValid_ = false;
    bool companionCacheValid_ = false;
    bool woodburyValid_ = false;
    bool woodburyActive_ = false;
    bool cachedIncludeCapacitors_ = false;
    SolveStatus lastStatus_ = SolveStatus::InvalidTopology;
};

} // namespace tweaker40::circuit
