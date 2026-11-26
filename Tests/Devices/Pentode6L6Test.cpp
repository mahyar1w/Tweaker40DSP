#include "../SpiceTempNetlist.h"
#include "Circuit/Devices/Pentode6L6.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define TWEAKER40_HAS_MALLINFO2 1
#else
#define TWEAKER40_HAS_MALLINFO2 0
#endif

namespace {

using tweaker40::circuit::kGroundIndex;
using tweaker40::circuit::NonlinearStamp;
using tweaker40::circuit::devices::evaluateKoren6L6;
using tweaker40::circuit::devices::Koren6L6Params;
using tweaker40::circuit::devices::Pentode6L6Device;
using tweaker40::circuit::devices::PentodeSample;

static_assert(noexcept(evaluateKoren6L6(430.0, 420.0, -43.0)));
static_assert(noexcept(std::declval<Pentode6L6Device&>().bind(0, 1, 2, 3, 4)));
static_assert(noexcept(std::declval<Pentode6L6Device&>().stamp()));
static_assert(noexcept(Pentode6L6Device::evaluateStamp(
    nullptr, std::span<const double>{}, std::span<double>{}, std::span<double>{})));

bool exactEqual(double a, double b)
{
    return std::abs(a - b) <= 0.0;
}

bool approxTol(double actual, double expected, double absTol, double relTol)
{
    if (!std::isfinite(actual) || !std::isfinite(expected))
        return false;
    const double diff = std::abs(actual - expected);
    return diff <= absTol + relTol * std::abs(expected);
}

double computeU(double vg2k, double vg1k, const Koren6L6Params& p)
{
    const double s = std::sqrt(p.kvb + vg2k * vg2k);
    return p.kp * (1.0 / p.mu + vg1k / s);
}

void testAnalyticalJacobianAgainstFiniteDifferences()
{
    const std::array<Koren6L6Params, 2> paramSets{{
        Koren6L6Params{},
        Koren6L6Params{9.5, 1.40, 1500.0, 4200.0, 52.0, 15.0, 900.0, 0.15, 1e-11},
    }};

    // Covers negative/low plate, nominal Class AB (430V, 420V, -43V), cutoff (-60V),
    // positive grid conduction (+5V & vgkCutoff knee), negative screen (-5V),
    // and extreme u clamping (u < -60 and u > 40).
    const std::array<double, 7> vpkGrid{-20.0, -2.0, 0.0, 5.0, 50.0, 250.0, 430.0};
    const std::array<double, 7> vg2kGrid{-5.0, 0.0, 10.0, 100.0, 250.0, 420.0, 460.0};
    const std::array<double, 9> vg1kGrid{-60.0, -43.0, -20.0, -5.0, 0.0, 0.2, 0.5, 5.0, 25.0};

    bool sawLowUClamp = false;
    bool sawHighUClamp = false;
    double maxRelOrAbsErr = 0.0;

    for (const auto& params : paramSets) {
        for (double vpk : vpkGrid) {
            for (double vg2k : vg2kGrid) {
                for (double vg1k : vg1kGrid) {
                    const double u = computeU(vg2k, vg1k, params);
                    if (u < -60.0)
                        sawLowUClamp = true;
                    if (u > 40.0)
                        sawHighUClamp = true;

                    const PentodeSample s = evaluateKoren6L6(vpk, vg2k, vg1k, params);
                    assert(std::isfinite(s.ip) && std::isfinite(s.ig2) && std::isfinite(s.ig1));
                    assert(std::isfinite(s.dIp_dVpk) && std::isfinite(s.dIp_dVg2k) &&
                           std::isfinite(s.dIp_dVg1k) && std::isfinite(s.dIg2_dVg2k) &&
                           std::isfinite(s.dIg2_dVg1k) && std::isfinite(s.dIg1_dVg1k));

                    // Step sizes tailored to stay inside smoothing knees without FD cancellation.
                    const double hp = 1e-6;
                    const double hg2 = (std::abs(vg2k) < 0.02) ? 1e-11 : 1e-6;
                    const double hg1Ip = 1e-6;
                    const double hg1Ig = (std::abs(vg1k - params.vgkCutoff) < 0.02) ? 1e-9 : 1e-6;

                    const PentodeSample spPlus = evaluateKoren6L6(vpk + hp, vg2k, vg1k, params);
                    const PentodeSample spMinus = evaluateKoren6L6(vpk - hp, vg2k, vg1k, params);
                    const PentodeSample sg2Plus = evaluateKoren6L6(vpk, vg2k + hg2, vg1k, params);
                    const PentodeSample sg2Minus = evaluateKoren6L6(vpk, vg2k - hg2, vg1k, params);
                    const PentodeSample sg1IpPlus = evaluateKoren6L6(vpk, vg2k, vg1k + hg1Ip, params);
                    const PentodeSample sg1IpMinus = evaluateKoren6L6(vpk, vg2k, vg1k - hg1Ip, params);
                    const PentodeSample sg1IgPlus = evaluateKoren6L6(vpk, vg2k, vg1k + hg1Ig, params);
                    const PentodeSample sg1IgMinus = evaluateKoren6L6(vpk, vg2k, vg1k - hg1Ig, params);

                    const double fdDipDvpk = (spPlus.ip - spMinus.ip) / (2.0 * hp);
                    const double fdDipDvg2k = (sg2Plus.ip - sg2Minus.ip) / (2.0 * hg2);
                    const double fdDipDvg1k = (sg1IpPlus.ip - sg1IpMinus.ip) / (2.0 * hg1Ip);
                    const double fdDig2Dvg2k = (sg2Plus.ig2 - sg2Minus.ig2) / (2.0 * hg2);
                    const double fdDig2Dvg1k = (sg1IpPlus.ig2 - sg1IpMinus.ig2) / (2.0 * hg1Ip);
                    const double fdDig1Dvg1k = (sg1IgPlus.ig1 - sg1IgMinus.ig1) / (2.0 * hg1Ig);

                    assert(approxTol(s.dIp_dVpk, fdDipDvpk, 1e-10, 1e-7));
                    assert(approxTol(s.dIp_dVg2k, fdDipDvg2k, 1e-10, 1e-7));
                    assert(approxTol(s.dIp_dVg1k, fdDipDvg1k, 1e-10, 1e-7));
                    assert(approxTol(s.dIg2_dVg2k, fdDig2Dvg2k, 1e-10, 1e-7));
                    assert(approxTol(s.dIg2_dVg1k, fdDig2Dvg1k, 1e-10, 1e-7));
                    assert(approxTol(s.dIg1_dVg1k, fdDig1Dvg1k, 1e-10, 1e-7));

                    const auto trackErr = [&](double a, double fd) {
                        const double scale = std::max(1.0, std::abs(fd));
                        maxRelOrAbsErr = std::max(maxRelOrAbsErr, std::abs(a - fd) / scale);
                    };
                    trackErr(s.dIp_dVpk, fdDipDvpk);
                    trackErr(s.dIp_dVg2k, fdDipDvg2k);
                    trackErr(s.dIp_dVg1k, fdDipDvg1k);
                    trackErr(s.dIg2_dVg2k, fdDig2Dvg2k);
                    trackErr(s.dIg2_dVg1k, fdDig2Dvg1k);
                    trackErr(s.dIg1_dVg1k, fdDig1Dvg1k);
                }
            }
        }
    }

    assert(sawLowUClamp && sawHighUClamp);
    assert(maxRelOrAbsErr < 1e-7);
    std::cout << "Analytical vs FD Jacobian max normalized error: " << maxRelOrAbsErr << "\n";
}

void testMonotonicityAndClassAbSanity()
{
    // Nominal 6L6GC Class AB quiescent point: Vpk = 430 V, Vg2k = 420 V, Vg1k = -43 V.
    const PentodeSample idle = evaluateKoren6L6(430.0, 420.0, -43.0);
    assert(idle.ip > 0.025 && idle.ip < 0.065);
    assert(idle.ig2 > 0.002 && idle.ig2 < idle.ip);
    assert(std::abs(idle.ig1) < 1e-9);
    assert(idle.dIp_dVpk > 0.0 && idle.dIp_dVg2k > 0.0 && idle.dIp_dVg1k > 0.0);
    assert(idle.dIg2_dVg2k > 0.0 && idle.dIg2_dVg1k > 0.0 && idle.dIg1_dVg1k > 0.0);

    // Cutoff at vg1k = -60 V vs nominal idle and driven grid.
    const PentodeSample cutoff = evaluateKoren6L6(430.0, 420.0, -60.0);
    const PentodeSample driven = evaluateKoren6L6(150.0, 420.0, 5.0);
    assert(cutoff.ip < idle.ip);
    assert(cutoff.ig2 < idle.ig2);
    assert(driven.ip > idle.ip);
    assert(driven.ig1 > 1e-3);

    // Monotonicity wrt Vpk at fixed Vg2k=420 V, Vg1k=-30 V.
    double prevIp = -1e9;
    for (double vpk : {-5.0, 0.0, 5.0, 25.0, 100.0, 250.0, 430.0, 500.0}) {
        const PentodeSample s = evaluateKoren6L6(vpk, 420.0, -30.0);
        assert(s.ip > prevIp);
        prevIp = s.ip;
    }

    // Monotonicity wrt Vg1k at fixed Vpk=300 V, Vg2k=420 V.
    prevIp = -1e9;
    double prevIg2 = -1e9;
    double prevIg1 = -1e9;
    for (double vg1k : {-60.0, -43.0, -25.0, -10.0, -1.0, 0.0, 0.2, 1.0, 5.0}) {
        const PentodeSample s = evaluateKoren6L6(300.0, 420.0, vg1k);
        assert(s.ip > prevIp);
        assert(s.ig2 > prevIg2);
        assert(s.ig1 > prevIg1);
        prevIp = s.ip;
        prevIg2 = s.ig2;
        prevIg1 = s.ig1;
    }

    // Monotonicity wrt Vg2k across active screen voltages at Vpk=300 V, Vg1k=-30 V.
    prevIp = -1e9;
    prevIg2 = -1e9;
    for (double vg2k : {150.0, 250.0, 350.0, 420.0, 450.0}) {
        const PentodeSample s = evaluateKoren6L6(300.0, vg2k, -30.0);
        assert(s.ip > prevIp);
        assert(s.ig2 > prevIg2);
        prevIp = s.ip;
        prevIg2 = s.ig2;
    }

    // Negative screen voltage keeps E1+ -> 0 cleanly without NaN or negative power blowup.
    const PentodeSample negScreen = evaluateKoren6L6(200.0, -5.0, -10.0);
    assert(std::isfinite(negScreen.ip) && std::isfinite(negScreen.ig2));
    assert(std::abs(negScreen.ip) < 1e-8 && std::abs(negScreen.ig2) < 1e-8);

    std::cout << "Class AB idle: Ip=" << (idle.ip * 1e3) << " mA, Ig2=" << (idle.ig2 * 1e3)
              << " mA, gm=" << (idle.dIp_dVg1k * 1e3) << " mS\n";
}

void verifyStampJacobianVsFd(Pentode6L6Device& dev,
                             std::size_t dim,
                             const std::vector<double>& unknowns)
{
    NonlinearStamp stamp = dev.stamp();
    std::vector<double> f0(dim, 0.0);
    std::vector<double> j0(dim * dim, 0.0);
    assert(stamp.evaluate(stamp.context, unknowns, f0, j0));

    constexpr double h = 1e-6;
    for (std::size_t col = 0; col < dim; ++col) {
        std::vector<double> xPlus = unknowns;
        std::vector<double> xMinus = unknowns;
        xPlus[col] += h;
        xMinus[col] -= h;

        std::vector<double> fPlus(dim, 0.0);
        std::vector<double> fMinus(dim, 0.0);
        std::vector<double> jScratch(dim * dim, 0.0);
        assert(stamp.evaluate(stamp.context, xPlus, fPlus, jScratch));
        assert(stamp.evaluate(stamp.context, xMinus, fMinus, jScratch));

        for (std::size_t row = 0; row < dim; ++row) {
            const double fd = (fPlus[row] - fMinus[row]) / (2.0 * h);
            assert(approxTol(j0[row * dim + col], fd, 1e-10, 1e-7));
        }
    }
}

void testDeviceStampingAndContainment()
{
    // Floating cathode in a 6-unknown system (P=4, G2=1, G1=5, K=2) with pre-seeded buffers.
    {
        constexpr std::size_t dim = 6;
        constexpr std::size_t pIdx = 4;
        constexpr std::size_t g2Idx = 1;
        constexpr std::size_t g1Idx = 5;
        constexpr std::size_t kIdx = 2;

        Pentode6L6Device dev;
        assert(dev.bind(pIdx, g2Idx, g1Idx, kIdx, dim));
        NonlinearStamp stamp = dev.stamp();

        // Vpk=360 V, Vg2k=390 V, Vg1k=+2.0 V (active + positive grid conduction).
        const std::vector<double> x{12.0, 415.0, 25.0, -7.0, 385.0, 27.0};
        std::vector<double> f{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        std::vector<double> j(dim * dim, 0.25);

        assert(stamp.evaluate(stamp.context, x, f, j));

        // Unbound indices (0 and 3) must remain untouched.
        assert(exactEqual(f[0], 1.0) && exactEqual(f[3], 4.0));
        // KCL conservation: added (Fp + Fg2 + Fg1 + Fk) == 0.
        const double dFp = f[pIdx] - 5.0;
        const double dFg2 = f[g2Idx] - 2.0;
        const double dFg1 = f[g1Idx] - 6.0;
        const double dFk = f[kIdx] - 3.0;
        assert(std::abs(dFp + dFg2 + dFg1 + dFk) < 1e-13);

        // Zero-seeded residual/Jacobian checks row/col sums, cathode column/row sign symmetry, and FD match.
        std::vector<double> fZero(dim, 0.0);
        std::vector<double> jZero(dim * dim, 0.0);
        assert(stamp.evaluate(stamp.context, x, fZero, jZero));

        for (std::size_t r = 0; r < dim; ++r) {
            double rowSum = 0.0;
            double colSum = 0.0;
            for (std::size_t c = 0; c < dim; ++c) {
                rowSum += jZero[r * dim + c];
                colSum += jZero[c * dim + r];
            }
            assert(std::abs(rowSum) < 1e-13);
            assert(std::abs(colSum) < 1e-13);
        }

        // Verify cathode Jacobian column is exact negative sum of P, G2, G1 columns,
        // and cathode row is exact negative sum of P, G2, G1 rows.
        for (std::size_t node : {pIdx, g2Idx, g1Idx, kIdx}) {
            const double sumCols = jZero[node * dim + pIdx] + jZero[node * dim + g2Idx] +
                                   jZero[node * dim + g1Idx];
            assert(std::abs(jZero[node * dim + kIdx] + sumCols) < 1e-13);

            const double sumRows = jZero[pIdx * dim + node] + jZero[g2Idx * dim + node] +
                                   jZero[g1Idx * dim + node];
            assert(std::abs(jZero[kIdx * dim + node] + sumRows) < 1e-13);
        }

        verifyStampJacobianVsFd(dev, dim, x);
    }

    // kGroundIndex combinations and triode-strapped (P == G2) connection.
    {
        Pentode6L6Device groundedK;
        assert(groundedK.bind(0, 1, 2, kGroundIndex, 3));
        verifyStampJacobianVsFd(groundedK, 3, {430.0, 420.0, -43.0});

        Pentode6L6Device groundedG1;
        assert(groundedG1.bind(0, 1, kGroundIndex, 2, 3));
        verifyStampJacobianVsFd(groundedG1, 3, {420.0, 410.0, 35.0});

        Pentode6L6Device triodeStrapped;
        assert(triodeStrapped.bind(0, 0, 1, 2, 3));
        verifyStampJacobianVsFd(triodeStrapped, 3, {320.0, -18.0, 5.0});

        Pentode6L6Device allGrounded;
        assert(allGrounded.bind(kGroundIndex, kGroundIndex, kGroundIndex, kGroundIndex, 2));
        std::vector<double> f(2, 7.0);
        std::vector<double> j(4, 3.0);
        assert(allGrounded.stamp().evaluate(
            allGrounded.stamp().context, std::vector<double>{1.0, 2.0}, f, j));
        assert(exactEqual(f[0], 7.0) && exactEqual(f[1], 7.0));
        for (double entry : j)
            assert(exactEqual(entry, 3.0));
    }

    // Invalid bindings, dimension mismatches, non-finite inputs, and invalid params must return false
    // without mutating residual or jacobian.
    {
        Pentode6L6Device unbound;
        std::vector<double> x{400.0, 400.0, -40.0, 0.0};
        std::vector<double> f{1.25, -2.5, 3.75, -0.5};
        std::vector<double> j(16, 0.5);
        const auto fOrig = f;
        const auto jOrig = j;

        assert(!Pentode6L6Device::evaluateStamp(nullptr, x, f, j));
        assert(!unbound.stamp().evaluate(unbound.stamp().context, x, f, j));
        assert(f == fOrig && j == jOrig);

        Pentode6L6Device badIdx;
        assert(!badIdx.bind(4, 0, 1, 2, 4));
        assert(!badIdx.stamp().evaluate(badIdx.stamp().context, x, f, j));
        assert(!badIdx.bind(0, 4, 1, 2, 4));
        assert(!badIdx.bind(0, 1, 4, 2, 4));
        assert(!badIdx.bind(0, 1, 2, 4, 4));
        assert(!badIdx.bind(0, 1, 2, 3, 0));

        Koren6L6Params badParam;
        badParam.kg2 = 0.0;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = Koren6L6Params{};
        badParam.kvb = -1.0;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = Koren6L6Params{};
        badParam.gmin = -1e-12;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = Koren6L6Params{};
        badParam.vgkCutoff = std::numeric_limits<double>::quiet_NaN();
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));

        Pentode6L6Device valid;
        assert(valid.bind(0, 1, 2, 3, 4));
        NonlinearStamp st = valid.stamp();
        std::vector<double> fBad(3, 0.0);
        std::vector<double> jBad(15, 0.0);
        assert(!st.evaluate(st.context, std::vector<double>{1.0, 2.0, 3.0}, f, j));
        assert(!st.evaluate(st.context, x, fBad, j));
        assert(!st.evaluate(st.context, x, f, jBad));
        assert(!st.evaluate(st.context, std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0}, f, j));
        assert(!st.evaluate(st.context, std::vector<double>{100.0, std::numeric_limits<double>::infinity(), 0.0, 0.0}, f, j));
        assert(!st.evaluate(st.context, std::vector<double>{100.0, 1e250, 0.0, 0.0}, f, j));
        assert(f == fOrig && j == jOrig);
    }

    // Standalone evaluateKoren6L6 NaN/Inf/invalid parameter containment.
    {
        const PentodeSample nanRes = evaluateKoren6L6(400.0, std::numeric_limits<double>::quiet_NaN(), -40.0);
        assert(exactEqual(nanRes.ip, 0.0) && exactEqual(nanRes.ig2, 0.0) && exactEqual(nanRes.ig1, 0.0) &&
               exactEqual(nanRes.dIp_dVpk, 0.0) && exactEqual(nanRes.dIp_dVg2k, 0.0) &&
               exactEqual(nanRes.dIp_dVg1k, 0.0) && exactEqual(nanRes.dIg2_dVg2k, 0.0) &&
               exactEqual(nanRes.dIg2_dVg1k, 0.0) && exactEqual(nanRes.dIg1_dVg1k, 0.0));

        Koren6L6Params bad;
        bad.kp = 0.0;
        const PentodeSample badRes = evaluateKoren6L6(400.0, 400.0, -40.0, bad);
        assert(exactEqual(badRes.ip, 0.0) && exactEqual(badRes.ig2, 0.0) && exactEqual(badRes.ig1, 0.0));
    }

    // Zero heap allocations in evaluateStamp.
    {
        Pentode6L6Device dev;
        assert(dev.bind(0, 1, 2, 3, 4));
        NonlinearStamp st = dev.stamp();
        const std::array<double, 4> x{430.0, 420.0, -40.0, 1.5};
        std::array<double, 4> f{};
        std::array<double, 16> j{};

        assert(st.evaluate(st.context, x, f, j));
#if TWEAKER40_HAS_MALLINFO2
        const auto before = mallinfo2();
#endif
        for (int iter = 0; iter < 10000; ++iter) {
            f.fill(0.0);
            j.fill(0.0);
            assert(st.evaluate(st.context, x, f, j));
        }
#if TWEAKER40_HAS_MALLINFO2
        const auto after = mallinfo2();
        assert(after.uordblks == before.uordblks);
#endif
    }
}

struct NgspiceDcRow {
    double vp = 0.0;
    double vg2 = 0.0;
    double vg1 = 0.0;
    double ip = 0.0;
    double ig2 = 0.0;
    double ig1 = 0.0;
};

bool parseNgspiceDcRow(const std::string& line, NgspiceDcRow& out)
{
    std::istringstream iss(line);
    std::string idxTok;
    double vSweep = 0.0;
    if (!(iss >> idxTok))
        return false;
    for (char ch : idxTok) {
        if (ch < '0' || ch > '9')
            return false;
    }
    return static_cast<bool>(
        iss >> vSweep >> out.vp >> out.vg2 >> out.vg1 >> out.ip >> out.ig2 >> out.ig1);
}

void testNgspiceDcCurveComparison()
{
    const SpiceTempNetlist netlistFile;
    const char* netlistPath = netlistFile.path();

    {
        std::ofstream cir(netlistPath);
        assert(cir.is_open());
        cir << "Tweaker40DSP 6L6GC Koren DC curve comparison\n"
            << ".options reltol=1e-10 abstol=1e-15\n"
            << ".subckt PENTODE_6L6_KOREN P G2 G1 K PARAMS: mu=8.7 ex=1.35 kg1=1460.0 kg2=4500.0 kp=48.0 kvb=12.0 rgi=1000.0 vg0=0.2 gmin=1e-12\n"
            << ".func koren_u(vg2k, vg1k) { kp * (1.0/mu + vg1k / sqrt(kvb + vg2k*vg2k)) }\n"
            << ".func koren_sp(u) { u > 40.0 ? u : ln(1.0 + exp(max(-60.0, min(40.0, u)))) }\n"
            << ".func koren_e1(vg2k, vg1k) { (vg2k / kp) * koren_sp(koren_u(vg2k, vg1k)) }\n"
            << ".func koren_e1p(e1) { 0.5 * (e1 + sqrt(e1*e1 + 1e-14)) }\n"
            << ".func koren_vgp(vg1k) { 0.5 * ((vg1k - vg0) + sqrt((vg1k - vg0)*(vg1k - vg0) + 1e-12)) }\n"
            << "Bp P K I = { (2.0/kg1) * pwr(koren_e1p(koren_e1(v(G2,K), v(G1,K))), ex) * atan(v(P,K)/sqrt(kvb)) + gmin * v(P,K) }\n"
            << "Bg2 G2 K I = { (2.0/kg2) * pwr(koren_e1p(koren_e1(v(G2,K), v(G1,K))), ex) + gmin * v(G2,K) }\n"
            << "Bg1 G1 K I = { (1.0/rgi) * pwr(koren_vgp(v(G1,K)), 1.5) + gmin * v(G1,K) }\n"
            << ".ends PENTODE_6L6_KOREN\n"
            << "Vp p 0 DC 0\n"
            << "Vg2 g2 0 DC 420\n"
            << "Vg1 g1 0 DC 0\n"
            << "Vk k 0 DC 0\n"
            << "X1 p g2 g1 k PENTODE_6L6_KOREN\n"
            << ".dc Vp -10 490 50 Vg1 -60 5 13\n"
            << ".control\n"
            << "set width=240\n"
            << "set numdgt=12\n"
            << "set nobreak\n"
            << "run\n"
            << "let vp_out = v(p)\n"
            << "let vg2_out = v(g2)\n"
            << "let vg1_out = v(g1)\n"
            << "let ip_out = -i(Vp)\n"
            << "let ig2_out = -i(Vg2)\n"
            << "let ig1_out = -i(Vg1)\n"
            << "print vp_out vg2_out vg1_out ip_out ig2_out ig1_out\n"
            << ".endc\n"
            << ".end\n";
    }

    FILE* pipe = popen((std::string("ngspice -b ") + netlistPath + " 2>&1").c_str(), "r");
    assert(pipe != nullptr);

    std::vector<NgspiceDcRow> rows;
    std::array<char, 512> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        NgspiceDcRow row{};
        if (parseNgspiceDcRow(buffer.data(), row))
            rows.push_back(row);
    }
    assert(pclose(pipe) == 0);
    assert(rows.size() == 66); // 11 Vp points x 6 Vg1 points

    double maxIpErr = 0.0;
    double maxIg2Err = 0.0;
    double maxIg1Err = 0.0;
    for (const auto& row : rows) {
        const PentodeSample s = evaluateKoren6L6(row.vp, row.vg2, row.vg1);
        maxIpErr = std::max(maxIpErr, std::abs(s.ip - row.ip));
        maxIg2Err = std::max(maxIg2Err, std::abs(s.ig2 - row.ig2));
        maxIg1Err = std::max(maxIg1Err, std::abs(s.ig1 - row.ig1));
    }

    std::cout << "ngspice PENTODE_6L6_KOREN DC comparison (66 points): maxIpErr="
              << maxIpErr << " A, maxIg2Err=" << maxIg2Err << " A, maxIg1Err="
              << maxIg1Err << " A\n";
    assert(maxIpErr < 1e-6);
    assert(maxIg2Err < 1e-6);
    assert(maxIg1Err < 1e-6);
}

void testReferenceConsistencyAndThroughput()
{
    const auto referenceEval = [](double vpk, double vg2k, double vg1k, const Koren6L6Params& p) -> PentodeSample {
        const double vg2kSq = vg2k * vg2k;
        const double s2 = p.kvb + vg2kSq;
        const double s = std::sqrt(s2);
        const double u = p.kp * (1.0 / p.mu + vg1k / s);
        const double uClamped = std::max(-60.0, std::min(40.0, u));
        const double sp = (u > 40.0) ? u : std::log1p(std::exp(uClamped));
        const double dspDu = (u > 40.0) ? 1.0 : ((u < -60.0) ? 0.0 : (std::exp(u) / (1.0 + std::exp(u))));
        const double e1 = (vg2k / p.kp) * sp;
        const double dE1_dVg2k = sp / p.kp - dspDu * (vg1k / s) * (vg2kSq / s2);
        const double dE1_dVg1k = dspDu * (vg2k / s);
        const double rp = std::sqrt(e1 * e1 + 1e-14);
        const double e1Plus = (e1 >= 0.0) ? 0.5 * (e1 + rp) : (0.5 * 1e-14) / (rp - e1);
        const double dE1Plus_dE1 = e1Plus / rp;
        const double e1Pow = std::pow(e1Plus, p.ex);
        const double dPow_dE1 = p.ex * std::pow(e1Plus, p.ex - 1.0) * dE1Plus_dE1;
        const double sqrtKvb = std::sqrt(p.kvb);
        const double atanTerm = std::atan(vpk / sqrtKvb);
        const double dAtan_dVpk = sqrtKvb / (p.kvb + vpk * vpk);
        const double dg = vg1k - p.vgkCutoff;
        const double rg = std::sqrt(dg * dg + 1e-12);
        const double vgPlus = (dg >= 0.0) ? 0.5 * (dg + rg) : (0.5 * 1e-12) / (rg - dg);
        const double sqrtVg = std::sqrt(vgPlus);
        return PentodeSample{
            (2.0 / p.kg1) * e1Pow * atanTerm + p.gmin * vpk,
            (2.0 / p.kg2) * e1Pow + p.gmin * vg2k,
            (vgPlus * sqrtVg) / p.rgi + p.gmin * vg1k,
            (2.0 / p.kg1) * e1Pow * dAtan_dVpk + p.gmin,
            (2.0 / p.kg1) * atanTerm * dPow_dE1 * dE1_dVg2k,
            (2.0 / p.kg1) * atanTerm * dPow_dE1 * dE1_dVg1k,
            (2.0 / p.kg2) * dPow_dE1 * dE1_dVg2k + p.gmin,
            (2.0 / p.kg2) * dPow_dE1 * dE1_dVg1k,
            (1.5 * sqrtVg / p.rgi) * (vgPlus / rg) + p.gmin,
        };
    };

    const std::array<Koren6L6Params, 2> paramSets{{
        Koren6L6Params{},
        Koren6L6Params{9.5, 1.40, 1500.0, 4200.0, 52.0, 15.0, 900.0, 0.15, 1e-11},
    }};
    double maxNormErr = 0.0;
    for (const auto& p : paramSets) {
        for (double vpk : {-20.0, 0.0, 5.0, 250.0, 430.0}) {
            for (double vg2k : {-5.0, 0.0, 100.0, 420.0}) {
                for (double vg1k : {-60.0, -43.0, -5.0, 0.2, 5.0, 25.0}) {
                    const PentodeSample actual = evaluateKoren6L6(vpk, vg2k, vg1k, p);
                    const PentodeSample ref = referenceEval(vpk, vg2k, vg1k, p);
                    const auto checkField = [&](double a, double r) {
                        const double err = std::abs(a - r) / std::max(1.0, std::abs(r));
                        maxNormErr = std::max(maxNormErr, err);
                        assert(err <= 1e-14);
                    };
                    checkField(actual.ip, ref.ip);
                    checkField(actual.ig2, ref.ig2);
                    checkField(actual.ig1, ref.ig1);
                    checkField(actual.dIp_dVpk, ref.dIp_dVpk);
                    checkField(actual.dIp_dVg2k, ref.dIp_dVg2k);
                    checkField(actual.dIp_dVg1k, ref.dIp_dVg1k);
                    checkField(actual.dIg2_dVg2k, ref.dIg2_dVg2k);
                    checkField(actual.dIg2_dVg1k, ref.dIg2_dVg1k);
                    checkField(actual.dIg1_dVg1k, ref.dIg1_dVg1k);
                }
            }
        }
    }

    constexpr int kIters = 500000;
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        const double vpk = 200.0 + 0.25 * static_cast<double>(i & 1023);
        const double vg2k = 380.0 + 0.05 * static_cast<double>(i & 511);
        const double vg1k = -45.0 + 0.1 * static_cast<double>(i & 255);
        const PentodeSample s = evaluateKoren6L6(vpk, vg2k, vg1k);
        sink += s.ip + s.ig2 + s.dIp_dVg1k;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double nsPerEval = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
    assert(std::isfinite(sink));
    std::cout << "6L6 reference consistency maxNormErr=" << maxNormErr
              << ", throughput=" << nsPerEval << " ns/eval (sink=" << sink << ")\n";
}

} // namespace

int main()
{
    testAnalyticalJacobianAgainstFiniteDifferences();
    testMonotonicityAndClassAbSanity();
    testDeviceStampingAndContainment();
    testNgspiceDcCurveComparison();
    testReferenceConsistencyAndThroughput();
    std::cout << "All Pentode6L6 tests passed.\n";
    return 0;
}
