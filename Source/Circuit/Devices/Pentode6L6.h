#pragma once

#include "Circuit/Interface.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace tweaker40::circuit::devices {

// C^infinity-smoothed Norman Koren 6L6GC / JJ 6L6GC beam-pentode parameters.
// Provenance: N. Koren pentode model with smooth softplus / hyperbolic-sqrt / atan
// regularizations frozen in INTERFACES.md for Newton-Raphson MNA convergence.
struct Koren6L6Params {
    double mu = 8.7;
    double ex = 1.35;
    double kg1 = 1460.0;
    double kg2 = 4500.0;
    double kp = 48.0;
    double kvb = 12.0;
    double rgi = 1000.0;
    double vgkCutoff = 0.2;
    double gmin = 1e-12;
};

struct PentodeSample {
    double ip = 0.0;
    double ig2 = 0.0;
    double ig1 = 0.0;
    double dIp_dVpk = 0.0;
    double dIp_dVg2k = 0.0;
    double dIp_dVg1k = 0.0;
    double dIg2_dVg2k = 0.0;
    double dIg2_dVg1k = 0.0;
    double dIg1_dVg1k = 0.0;
};

namespace detail {

inline bool isValidKoren6L6Params(const Koren6L6Params& p) noexcept
{
    return std::isfinite(p.mu) && p.mu > 0.0 &&
           std::isfinite(p.ex) && p.ex > 0.0 &&
           std::isfinite(p.kg1) && p.kg1 > 0.0 &&
           std::isfinite(p.kg2) && p.kg2 > 0.0 &&
           std::isfinite(p.kp) && p.kp > 0.0 &&
           std::isfinite(p.kvb) && p.kvb > 0.0 &&
           std::isfinite(p.rgi) && p.rgi > 0.0 &&
           std::isfinite(p.vgkCutoff) &&
           std::isfinite(p.gmin) && p.gmin >= 0.0;
}

inline bool isValidPentodeTerminalIndex(std::size_t idx, std::size_t dim) noexcept
{
    return idx == kGroundIndex || idx < dim;
}

// The public evaluator or bind() has already validated the model parameters.
inline bool tryEvaluateKoren6L6(double vpk,
                                double vg2k,
                                double vg1k,
                                const Koren6L6Params& p,
                                PentodeSample& out) noexcept
{
    out = PentodeSample{};
    if (!std::isfinite(vpk) || !std::isfinite(vg2k) || !std::isfinite(vg1k)) {
        return false;
    }

    constexpr double kE1SmoothEps = 1e-14;
    constexpr double kVgSmoothEps = 1e-12;

    const double vg2kSq = vg2k * vg2k;
    const double s2 = p.kvb + vg2kSq;
    const double s = std::sqrt(s2);
    if (!std::isfinite(s) || s <= 0.0)
        return false;

    const double u = p.kp * (1.0 / p.mu + vg1k / s);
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

    const double e1 = (vg2k / p.kp) * sp;
    const double dE1_dVg2k = sp / p.kp - dspDu * (vg1k / s) * (vg2kSq / s2);
    const double dE1_dVg1k = dspDu * (vg2k / s);

    // Rationalized hyperbolic-sqrt avoids cancellation for E1 < 0 while keeping E1+ > 0.
    const double rp = std::sqrt(e1 * e1 + kE1SmoothEps);
    if (!std::isfinite(rp) || rp <= 0.0)
        return false;
    const double e1Plus = (e1 >= 0.0) ? 0.5 * (e1 + rp) : (0.5 * kE1SmoothEps) / (rp - e1);
    const double dE1Plus_dE1 = e1Plus / rp;

    double e1Pow = 0.0;
    double dPow_dE1Plus = 0.0;
    if (e1Plus > 0.0) {
        const double e1PowExMinus1 = std::pow(e1Plus, p.ex - 1.0);
        e1Pow = e1Plus * e1PowExMinus1;
        dPow_dE1Plus = p.ex * e1PowExMinus1;
    }
    const double dPow_dE1 = dPow_dE1Plus * dE1Plus_dE1;
    const double dPow_dVg2k = dPow_dE1 * dE1_dVg2k;
    const double dPow_dVg1k = dPow_dE1 * dE1_dVg1k;

    const double sqrtKvb = std::sqrt(p.kvb);
    const double atanTerm = std::atan(vpk / sqrtKvb);
    const double dAtan_dVpk = sqrtKvb / (p.kvb + vpk * vpk);

    const double plateScale = 2.0 / p.kg1;
    const double screenScale = 2.0 / p.kg2;

    const double ip = plateScale * e1Pow * atanTerm + p.gmin * vpk;
    const double dIp_dVpk = plateScale * e1Pow * dAtan_dVpk + p.gmin;
    const double dIp_dVg2k = plateScale * atanTerm * dPow_dVg2k;
    const double dIp_dVg1k = plateScale * atanTerm * dPow_dVg1k;

    const double ig2 = screenScale * e1Pow + p.gmin * vg2k;
    const double dIg2_dVg2k = screenScale * dPow_dVg2k + p.gmin;
    const double dIg2_dVg1k = screenScale * dPow_dVg1k;

    const double dg = vg1k - p.vgkCutoff;
    const double rg = std::sqrt(dg * dg + kVgSmoothEps);
    if (!std::isfinite(rg) || rg <= 0.0)
        return false;
    const double vgPlus = (dg >= 0.0) ? 0.5 * (dg + rg) : (0.5 * kVgSmoothEps) / (rg - dg);
    const double dVgPlus_dVg1k = vgPlus / rg;
    const double sqrtVgPlus = std::sqrt(vgPlus);

    const double ig1 = (vgPlus * sqrtVgPlus) / p.rgi + p.gmin * vg1k;
    const double dIg1_dVg1k = (1.5 * sqrtVgPlus / p.rgi) * dVgPlus_dVg1k + p.gmin;

    if (!std::isfinite(ip) || !std::isfinite(ig2) || !std::isfinite(ig1) ||
        !std::isfinite(dIp_dVpk) || !std::isfinite(dIp_dVg2k) || !std::isfinite(dIp_dVg1k) ||
        !std::isfinite(dIg2_dVg2k) || !std::isfinite(dIg2_dVg1k) || !std::isfinite(dIg1_dVg1k)) {
        return false;
    }

    out = PentodeSample{
        ip, ig2, ig1,
        dIp_dVpk, dIp_dVg2k, dIp_dVg1k,
        dIg2_dVg2k, dIg2_dVg1k, dIg1_dVg1k
    };
    return true;
}

} // namespace detail

inline PentodeSample evaluateKoren6L6(double vpk,
                                      double vg2k,
                                      double vg1k,
                                      const Koren6L6Params& p = {}) noexcept
{
    PentodeSample sample{};
    if (!detail::isValidKoren6L6Params(p) || !detail::tryEvaluateKoren6L6(vpk, vg2k, vg1k, p, sample))
        return PentodeSample{};
    return sample;
}

// Binds a 6L6GC pentode (Plate, Screen, Grid, Cathode) to MNA unknown indices and stamps KCL
// currents leaving nodes (+ip at P, +ig2 at G2, +ig1 at G1, -(ip + ig2 + ig1) at K) and 4x4 Jacobian.
class Pentode6L6Device {
public:
    bool bind(std::size_t plateIdx,
              std::size_t screenIdx,
              std::size_t gridIdx,
              std::size_t cathodeIdx,
              std::size_t systemDimension,
              Koren6L6Params p = {}) noexcept
    {
        bound_ = false;
        plateIdx_ = plateIdx;
        screenIdx_ = screenIdx;
        gridIdx_ = gridIdx;
        cathodeIdx_ = cathodeIdx;
        dimension_ = systemDimension;
        params_ = p;

        if (systemDimension == 0 || systemDimension > std::numeric_limits<std::size_t>::max() / systemDimension ||
            !detail::isValidKoren6L6Params(p))
            return false;
        if (!detail::isValidPentodeTerminalIndex(plateIdx, systemDimension) ||
            !detail::isValidPentodeTerminalIndex(screenIdx, systemDimension) ||
            !detail::isValidPentodeTerminalIndex(gridIdx, systemDimension) ||
            !detail::isValidPentodeTerminalIndex(cathodeIdx, systemDimension)) {
            return false;
        }

        bound_ = true;
        return true;
    }

    NonlinearStamp stamp() noexcept
    {
        return NonlinearStamp{this, &Pentode6L6Device::evaluateStamp};
    }

    static bool evaluateStamp(void* context,
                              std::span<const double> unknowns,
                              std::span<double> residual,
                              std::span<double> jacobian) noexcept
    {
        if (context == nullptr)
            return false;
        const auto* self = static_cast<const Pentode6L6Device*>(context);
        if (!self->bound_)
            return false;

        const std::size_t dim = self->dimension_;
        if (unknowns.size() != dim || residual.size() != dim ||
            jacobian.size() != dim * dim) {
            return false;
        }
        const double vp = (self->plateIdx_ == kGroundIndex) ? 0.0 : unknowns[self->plateIdx_];
        const double vg2 = (self->screenIdx_ == kGroundIndex) ? 0.0 : unknowns[self->screenIdx_];
        const double vg1 = (self->gridIdx_ == kGroundIndex) ? 0.0 : unknowns[self->gridIdx_];
        const double vk = (self->cathodeIdx_ == kGroundIndex) ? 0.0 : unknowns[self->cathodeIdx_];
        if (!std::isfinite(vp) || !std::isfinite(vg2) ||
            !std::isfinite(vg1) || !std::isfinite(vk)) {
            return false;
        }

        const double vpk = vp - vk;
        const double vg2k = vg2 - vk;
        const double vg1k = vg1 - vk;

        PentodeSample s{};
        if (!detail::tryEvaluateKoren6L6(vpk, vg2k, vg1k, self->params_, s))
            return false;

        const double ik = -(s.ip + s.ig2 + s.ig1);
        const double dIp_dVk = -(s.dIp_dVpk + s.dIp_dVg2k + s.dIp_dVg1k);
        const double dIg2_dVk = -(s.dIg2_dVg2k + s.dIg2_dVg1k);
        const double dIg1_dVk = -s.dIg1_dVg1k;
        const double dIk_dVp = -s.dIp_dVpk;
        const double dIk_dVg2 = -(s.dIp_dVg2k + s.dIg2_dVg2k);
        const double dIk_dVg1 = -(s.dIp_dVg1k + s.dIg2_dVg1k + s.dIg1_dVg1k);
        const double dIk_dVk = -(dIp_dVk + dIg2_dVk + dIg1_dVk);

        if (!std::isfinite(ik) || !std::isfinite(dIp_dVk) || !std::isfinite(dIg2_dVk) ||
            !std::isfinite(dIg1_dVk) || !std::isfinite(dIk_dVp) || !std::isfinite(dIk_dVg2) ||
            !std::isfinite(dIk_dVg1) || !std::isfinite(dIk_dVk)) {
            return false;
        }

        if (self->plateIdx_ != kGroundIndex)
            residual[self->plateIdx_] += s.ip;
        if (self->screenIdx_ != kGroundIndex)
            residual[self->screenIdx_] += s.ig2;
        if (self->gridIdx_ != kGroundIndex)
            residual[self->gridIdx_] += s.ig1;
        if (self->cathodeIdx_ != kGroundIndex)
            residual[self->cathodeIdx_] += ik;

        const std::array<std::size_t, 4> nodes{
            self->plateIdx_, self->screenIdx_, self->gridIdx_, self->cathodeIdx_
        };
        const double jLocal[4][4] = {
            {s.dIp_dVpk, s.dIp_dVg2k, s.dIp_dVg1k, dIp_dVk},
            {0.0, s.dIg2_dVg2k, s.dIg2_dVg1k, dIg2_dVk},
            {0.0, 0.0, s.dIg1_dVg1k, dIg1_dVk},
            {dIk_dVp, dIk_dVg2, dIk_dVg1, dIk_dVk},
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
    std::size_t plateIdx_ = kGroundIndex;
    std::size_t screenIdx_ = kGroundIndex;
    std::size_t gridIdx_ = kGroundIndex;
    std::size_t cathodeIdx_ = kGroundIndex;
    std::size_t dimension_ = 0;
    Koren6L6Params params_{};
    bool bound_ = false;
};

} // namespace tweaker40::circuit::devices
