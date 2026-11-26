#pragma once

#include "Circuit/Interface.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace tweaker40::circuit::devices {

// C^infinity-smoothed Norman Koren 12AX7 phenomenological triode parameters.
// Provenance: N. Koren, "Improved Vacuum Tube Models for SPICE Simulations",
// Glass Audio 8(5), 1996, with smooth softplus / hyperbolic-sqrt regularizations
// frozen in INTERFACES.md for Newton-Raphson MNA convergence.
// Typical physical 12AX7 / ECC83 ranges:
//   mu in [85, 115], ex in [1.25, 1.55], kg1 in [800, 1400], kp in [400, 800],
//   kvb in [150, 500] V^2, rgi in [500, 5000] Ohm, vgkCutoff in [0.0, 0.5] V.
struct Koren12AX7Params {
    double mu = 100.0;
    double ex = 1.4;
    double kg1 = 1060.0;
    double kp = 600.0;
    double kvb = 300.0;
    double rgi = 2000.0;
    double vgkCutoff = 0.2;
    double gmin = 1e-12;
};

struct TriodeSample {
    double ip = 0.0;
    double ig = 0.0;
    double dIp_dVpk = 0.0;
    double dIp_dVgk = 0.0;
    double dIg_dVgk = 0.0;
};

namespace detail {

inline bool isValidKorenParams(const Koren12AX7Params& p) noexcept
{
    return std::isfinite(p.mu) && p.mu > 0.0 &&
           std::isfinite(p.ex) && p.ex > 0.0 &&
           std::isfinite(p.kg1) && p.kg1 > 0.0 &&
           std::isfinite(p.kp) && p.kp > 0.0 &&
           std::isfinite(p.kvb) && p.kvb > 0.0 &&
           std::isfinite(p.rgi) && p.rgi > 0.0 &&
           std::isfinite(p.vgkCutoff) &&
           std::isfinite(p.gmin) && p.gmin >= 0.0;
}

inline bool isValidTerminalIndex(std::size_t idx, std::size_t dim) noexcept
{
    return idx == kGroundIndex || idx < dim;
}

// The public evaluator or bind() has already validated the model parameters.
inline bool tryEvaluateKoren12AX7(double vpk,
                                  double vgk,
                                  const Koren12AX7Params& p,
                                  TriodeSample& out) noexcept
{
    out = TriodeSample{};
    if (!std::isfinite(vpk) || !std::isfinite(vgk))
        return false;

    constexpr double kE1SmoothEps = 1e-14;
    constexpr double kVgSmoothEps = 1e-12;

    const double vpkSq = vpk * vpk;
    const double s2 = p.kvb + vpkSq;
    const double s = std::sqrt(s2);
    if (!std::isfinite(s) || s <= 0.0)
        return false;

    const double u = p.kp * (1.0 / p.mu + vgk / s);
    if (!std::isfinite(u))
        return false;

    double sp = 0.0;
    double dspDu = 0.0;
    if (u > 40.0) {
        sp = u;
        dspDu = 1.0;
    } else if (u < -60.0) {
        sp = std::log1p(std::exp(-60.0));
        dspDu = 0.0;
    } else {
        const double eu = std::exp(u);
        sp = std::log1p(eu);
        dspDu = eu / (1.0 + eu);
    }

    const double e1 = (vpk / p.kp) * sp;
    const double dE1_dVpk = sp / p.kp - dspDu * (vgk / s) * (vpkSq / s2);
    const double dE1_dVgk = dspDu * (vpk / s);

    // Rationalized hyperbolic-sqrt keeps E1+ > 0 without cancellation for E1 < 0.
    const double rp = std::sqrt(e1 * e1 + kE1SmoothEps);
    if (!std::isfinite(rp) || rp <= 0.0)
        return false;
    const double e1Plus = (e1 >= 0.0) ? 0.5 * (e1 + rp) : (0.5 * kE1SmoothEps) / (rp - e1);
    const double dE1Plus_dE1 = e1Plus / rp;

    double e1Pow = 0.0;
    double dIp_dE1Plus = 0.0;
    if (e1Plus > 0.0) {
        const double e1PowExMinus1 = std::pow(e1Plus, p.ex - 1.0);
        e1Pow = e1Plus * e1PowExMinus1;
        dIp_dE1Plus = (2.0 * p.ex / p.kg1) * e1PowExMinus1;
    }
    const double dIp_dE1 = dIp_dE1Plus * dE1Plus_dE1;

    const double ip = (2.0 / p.kg1) * e1Pow + p.gmin * vpk;
    const double dIp_dVpk = dIp_dE1 * dE1_dVpk + p.gmin;
    const double dIp_dVgk = dIp_dE1 * dE1_dVgk;

    const double dg = vgk - p.vgkCutoff;
    const double rg = std::sqrt(dg * dg + kVgSmoothEps);
    if (!std::isfinite(rg) || rg <= 0.0)
        return false;
    const double vgPlus = (dg >= 0.0) ? 0.5 * (dg + rg) : (0.5 * kVgSmoothEps) / (rg - dg);
    const double dVgPlus_dVgk = vgPlus / rg;
    const double sqrtVgPlus = std::sqrt(vgPlus);

    const double ig = (vgPlus * sqrtVgPlus) / p.rgi + p.gmin * vgk;
    const double dIg_dVgk = (1.5 * sqrtVgPlus / p.rgi) * dVgPlus_dVgk + p.gmin;

    if (!std::isfinite(ip) || !std::isfinite(ig) ||
        !std::isfinite(dIp_dVpk) || !std::isfinite(dIp_dVgk) || !std::isfinite(dIg_dVgk)) {
        return false;
    }

    out = TriodeSample{ip, ig, dIp_dVpk, dIp_dVgk, dIg_dVgk};
    return true;
}

} // namespace detail

inline TriodeSample evaluateKoren12AX7(double vpk,
                                       double vgk,
                                       const Koren12AX7Params& p = {}) noexcept
{
    TriodeSample sample{};
    if (!detail::isValidKorenParams(p) || !detail::tryEvaluateKoren12AX7(vpk, vgk, p, sample))
        return TriodeSample{};
    return sample;
}

// Binds a 12AX7 triode (Plate, Grid, Cathode) to MNA unknown indices and stamps KCL
// currents leaving nodes (+ip at P, +ig at G, -(ip + ig) at K) and 3x3 Jacobian.
class Triode12AX7Device {
public:
    bool bind(std::size_t plateUnknownIdx,
              std::size_t gridUnknownIdx,
              std::size_t cathodeUnknownIdx,
              std::size_t systemDimension,
              Koren12AX7Params p = {}) noexcept
    {
        bound_ = false;
        plateIdx_ = plateUnknownIdx;
        gridIdx_ = gridUnknownIdx;
        cathodeIdx_ = cathodeUnknownIdx;
        dimension_ = systemDimension;
        params_ = p;

        if (systemDimension == 0 || systemDimension > std::numeric_limits<std::size_t>::max() / systemDimension ||
            !detail::isValidKorenParams(p))
            return false;
        if (!detail::isValidTerminalIndex(plateUnknownIdx, systemDimension) ||
            !detail::isValidTerminalIndex(gridUnknownIdx, systemDimension) ||
            !detail::isValidTerminalIndex(cathodeUnknownIdx, systemDimension)) {
            return false;
        }

        bound_ = true;
        return true;
    }

    NonlinearStamp stamp() noexcept
    {
        return NonlinearStamp{this, &Triode12AX7Device::evaluateStamp};
    }

    static bool evaluateStamp(void* context,
                              std::span<const double> unknowns,
                              std::span<double> residual,
                              std::span<double> jacobian) noexcept
    {
        if (context == nullptr)
            return false;
        const auto* self = static_cast<const Triode12AX7Device*>(context);
        if (!self->bound_)
            return false;

        const std::size_t dim = self->dimension_;
        if (unknowns.size() != dim || residual.size() != dim ||
            jacobian.size() != dim * dim) {
            return false;
        }
        const double vp = (self->plateIdx_ == kGroundIndex) ? 0.0 : unknowns[self->plateIdx_];
        const double vg = (self->gridIdx_ == kGroundIndex) ? 0.0 : unknowns[self->gridIdx_];
        const double vk = (self->cathodeIdx_ == kGroundIndex) ? 0.0 : unknowns[self->cathodeIdx_];
        if (!std::isfinite(vp) || !std::isfinite(vg) || !std::isfinite(vk))
            return false;

        const double vpk = vp - vk;
        const double vgk = vg - vk;

        TriodeSample s{};
        if (!detail::tryEvaluateKoren12AX7(vpk, vgk, self->params_, s))
            return false;

        const double ik = -(s.ip + s.ig);
        const double dIp_dVk = -(s.dIp_dVpk + s.dIp_dVgk);
        const double dIk_dVg = -(s.dIp_dVgk + s.dIg_dVgk);
        const double dIk_dVk = s.dIp_dVpk + s.dIp_dVgk + s.dIg_dVgk;
        if (!std::isfinite(ik) || !std::isfinite(dIp_dVk) ||
            !std::isfinite(dIk_dVg) || !std::isfinite(dIk_dVk)) {
            return false;
        }

        if (self->plateIdx_ != kGroundIndex)
            residual[self->plateIdx_] += s.ip;
        if (self->gridIdx_ != kGroundIndex)
            residual[self->gridIdx_] += s.ig;
        if (self->cathodeIdx_ != kGroundIndex)
            residual[self->cathodeIdx_] += ik;

        const std::array<std::size_t, 3> nodes{self->plateIdx_, self->gridIdx_, self->cathodeIdx_};
        const double jLocal[3][3] = {
            {s.dIp_dVpk, s.dIp_dVgk, dIp_dVk},
            {0.0, s.dIg_dVgk, -s.dIg_dVgk},
            {-s.dIp_dVpk, dIk_dVg, dIk_dVk},
        };
        for (std::size_t r = 0; r < 3; ++r) {
            if (nodes[r] == kGroundIndex)
                continue;
            const std::size_t rowOffset = nodes[r] * dim;
            for (std::size_t c = 0; c < 3; ++c) {
                if (nodes[c] == kGroundIndex || std::abs(jLocal[r][c]) <= 0.0)
                    continue;
                jacobian[rowOffset + nodes[c]] += jLocal[r][c];
            }
        }

        return true;
    }

private:
    std::size_t plateIdx_ = kGroundIndex;
    std::size_t gridIdx_ = kGroundIndex;
    std::size_t cathodeIdx_ = kGroundIndex;
    std::size_t dimension_ = 0;
    Koren12AX7Params params_{};
    bool bound_ = false;
};

} // namespace tweaker40::circuit::devices
