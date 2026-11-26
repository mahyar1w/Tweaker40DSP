#pragma once

#include "Circuit/Interface.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace tweaker40::circuit::devices {

// Smooth tanh-saturated behavioral NE5532 op-amp model frozen in INTERFACES.md.
// Matches ngspice subcircuit OPAMP_NE5532 (10^12 Ohm differential input resistance
// across INP/INN, output stage V_sat * tanh(A_OL * V_diff / V_sat) through R_out + gmin).
struct OpAmpNE5532Params {
    double openLoopGain = 1e5;
    double outputResistanceOhms = 50.0;
    double maxSwingVolts = 16.0;
    double gmin = 1e-12;
};

struct OpAmpSample {
    double iOut = 0.0;
    double dIOut_dVpos = 0.0;
    double dIOut_dVneg = 0.0;
    double dIOut_dVout = 0.0;
};

namespace detail {

inline bool isValidOpAmpParams(const OpAmpNE5532Params& p) noexcept
{
    return std::isfinite(p.openLoopGain) && p.openLoopGain > 0.0 &&
           std::isfinite(p.outputResistanceOhms) && p.outputResistanceOhms > 0.0 &&
           std::isfinite(p.maxSwingVolts) && p.maxSwingVolts > 0.0 &&
           std::isfinite(p.gmin) && p.gmin >= 0.0;
}

inline bool isValidOpAmpTerminalIndex(std::size_t idx, std::size_t dim) noexcept
{
    return idx == kGroundIndex || idx < dim;
}

// The public evaluator or bind() has already validated the model parameters.
inline bool tryEvaluateOpAmpNE5532(double vDiff,
                                   double vOutRel,
                                   const OpAmpNE5532Params& p,
                                   OpAmpSample& out) noexcept
{
    out = OpAmpSample{};
    if (!std::isfinite(vDiff) || !std::isfinite(vOutRel))
        return false;

    const double gainOverSat = p.openLoopGain / p.maxSwingVolts;
    const double x = gainOverSat * vDiff;
    if (!std::isfinite(gainOverSat) || !std::isfinite(x))
        return false;

    const double t = std::tanh(x);
    const double sech2 = 1.0 - t * t;
    const double vTarget = p.maxSwingVolts * t;

    const double invRout = 1.0 / p.outputResistanceOhms;
    const double iOut = (vOutRel - vTarget) * invRout + p.gmin * vOutRel;
    const double dIOut_dVpos = -(p.openLoopGain * sech2) * invRout;
    const double dIOut_dVneg = -dIOut_dVpos;
    const double dIOut_dVout = invRout + p.gmin;

    if (!std::isfinite(iOut) || !std::isfinite(dIOut_dVpos) ||
        !std::isfinite(dIOut_dVneg) || !std::isfinite(dIOut_dVout)) {
        return false;
    }

    out = OpAmpSample{iOut, dIOut_dVpos, dIOut_dVneg, dIOut_dVout};
    return true;
}

} // namespace detail

inline OpAmpSample evaluateOpAmpNE5532(double vDiff,
                                       double vOutRel,
                                       const OpAmpNE5532Params& p = {}) noexcept
{
    OpAmpSample sample{};
    if (!detail::isValidOpAmpParams(p) || !detail::tryEvaluateOpAmpNE5532(vDiff, vOutRel, p, sample))
        return OpAmpSample{};
    return sample;
}

// Binds an NE5532 op-amp (IN+, IN-, OUT, REF) to MNA unknown indices and stamps KCL
// currents leaving nodes (+iOut at OUT, -iOut at REF, +-1e-12*(V+ - V-) at IN+/IN-)
// and the exact 4x4 Jacobian.
class OpAmpNE5532Device {
public:
    static constexpr double kInputConductanceS = 1e-12; // Matches R_IN INP INN 1e12 in OPAMP_NE5532.

    bool bind(std::size_t posInputIdx,
              std::size_t negInputIdx,
              std::size_t outIdx,
              std::size_t refIdx,
              std::size_t systemDimension,
              OpAmpNE5532Params p = {}) noexcept
    {
        bound_ = false;
        posIdx_ = posInputIdx;
        negIdx_ = negInputIdx;
        outIdx_ = outIdx;
        refIdx_ = refIdx;
        dimension_ = systemDimension;
        params_ = p;

        if (systemDimension == 0 || systemDimension > std::numeric_limits<std::size_t>::max() / systemDimension ||
            !detail::isValidOpAmpParams(p))
            return false;
        if (!detail::isValidOpAmpTerminalIndex(posInputIdx, systemDimension) ||
            !detail::isValidOpAmpTerminalIndex(negInputIdx, systemDimension) ||
            !detail::isValidOpAmpTerminalIndex(outIdx, systemDimension) ||
            !detail::isValidOpAmpTerminalIndex(refIdx, systemDimension)) {
            return false;
        }

        bound_ = true;
        return true;
    }

    NonlinearStamp stamp() noexcept
    {
        return NonlinearStamp{this, &OpAmpNE5532Device::evaluateStamp};
    }

    static bool evaluateStamp(void* context,
                              std::span<const double> unknowns,
                              std::span<double> residual,
                              std::span<double> jacobian) noexcept
    {
        if (context == nullptr)
            return false;
        const auto* self = static_cast<const OpAmpNE5532Device*>(context);
        if (!self->bound_)
            return false;

        const std::size_t dim = self->dimension_;
        if (unknowns.size() != dim || residual.size() != dim ||
            jacobian.size() != dim * dim) {
            return false;
        }
        const double vPos = (self->posIdx_ == kGroundIndex) ? 0.0 : unknowns[self->posIdx_];
        const double vNeg = (self->negIdx_ == kGroundIndex) ? 0.0 : unknowns[self->negIdx_];
        const double vOut = (self->outIdx_ == kGroundIndex) ? 0.0 : unknowns[self->outIdx_];
        const double vRef = (self->refIdx_ == kGroundIndex) ? 0.0 : unknowns[self->refIdx_];
        if (!std::isfinite(vPos) || !std::isfinite(vNeg) ||
            !std::isfinite(vOut) || !std::isfinite(vRef)) {
            return false;
        }

        const double vDiff = vPos - vNeg;
        const double vOutRel = vOut - vRef;
        const double iIn = kInputConductanceS * vDiff;
        if (!std::isfinite(vDiff) || !std::isfinite(vOutRel) || !std::isfinite(iIn))
            return false;

        OpAmpSample s{};
        if (!detail::tryEvaluateOpAmpNE5532(vDiff, vOutRel, self->params_, s))
            return false;

        if (self->posIdx_ != kGroundIndex)
            residual[self->posIdx_] += iIn;
        if (self->negIdx_ != kGroundIndex)
            residual[self->negIdx_] -= iIn;
        if (self->outIdx_ != kGroundIndex)
            residual[self->outIdx_] += s.iOut;
        if (self->refIdx_ != kGroundIndex)
            residual[self->refIdx_] -= s.iOut;

        const std::array<std::size_t, 4> nodes{self->posIdx_, self->negIdx_, self->outIdx_, self->refIdx_};
        const double jLocal[4][4] = {
            {kInputConductanceS, -kInputConductanceS, 0.0, 0.0},
            {-kInputConductanceS, kInputConductanceS, 0.0, 0.0},
            {s.dIOut_dVpos, s.dIOut_dVneg, s.dIOut_dVout, -s.dIOut_dVout},
            {-s.dIOut_dVpos, -s.dIOut_dVneg, -s.dIOut_dVout, s.dIOut_dVout},
        };
        for (std::size_t r = 0; r < 4; ++r) {
            if (nodes[r] == kGroundIndex)
                continue;
            const std::size_t rowOffset = nodes[r] * dim;
            for (std::size_t c = 0; c < 4; ++c) {
                if (nodes[c] == kGroundIndex || std::abs(jLocal[r][c]) <= 0.0)
                    continue;
                jacobian[rowOffset + nodes[c]] += jLocal[r][c];
            }
        }

        return true;
    }

private:
    std::size_t posIdx_ = kGroundIndex;
    std::size_t negIdx_ = kGroundIndex;
    std::size_t outIdx_ = kGroundIndex;
    std::size_t refIdx_ = kGroundIndex;
    std::size_t dimension_ = 0;
    OpAmpNE5532Params params_{};
    bool bound_ = false;
};

} // namespace tweaker40::circuit::devices
