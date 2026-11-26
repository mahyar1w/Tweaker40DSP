#include "../SpiceTempNetlist.h"
#include "Circuit/Devices/Triode12AX7.h"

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
using tweaker40::circuit::devices::evaluateKoren12AX7;
using tweaker40::circuit::devices::Koren12AX7Params;
using tweaker40::circuit::devices::Triode12AX7Device;
using tweaker40::circuit::devices::TriodeSample;

static_assert(noexcept(evaluateKoren12AX7(100.0, -1.0)));
static_assert(noexcept(std::declval<Triode12AX7Device&>().bind(0, 1, 2, 3)));
static_assert(noexcept(std::declval<Triode12AX7Device&>().stamp()));
static_assert(noexcept(Triode12AX7Device::evaluateStamp(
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

void testAnalyticalJacobianAgainstFiniteDifferences()
{
    const std::array<Koren12AX7Params, 2> paramSets{{
        Koren12AX7Params{},
        Koren12AX7Params{95.0, 1.35, 1150.0, 550.0, 250.0, 1500.0, 0.15, 1e-11},
    }};

    // Covers negative plate, saturation near 0 V, active amplification, cutoff, deep cutoff (u < -60),
    // and positive grid conduction including around vgkCutoff.
    const std::array<double, 15> vpkGrid{
        -100.0, -25.0, -5.0, -0.5, 0.0, 0.05, 0.5, 2.0, 10.0, 50.0, 100.0, 175.0, 250.0, 300.0, 350.0
    };
    const std::array<double, 16> vgkGrid{
        -12.0, -6.0, -4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 2.0, 3.0
    };

    double maxRelOrAbsErr = 0.0;
    for (const auto& params : paramSets) {
        for (double vpk : vpkGrid) {
            for (double vgk : vgkGrid) {
                const TriodeSample s = evaluateKoren12AX7(vpk, vgk, params);
                assert(std::isfinite(s.ip) && std::isfinite(s.ig));
                assert(std::isfinite(s.dIp_dVpk) && std::isfinite(s.dIp_dVgk) && std::isfinite(s.dIg_dVgk));

                // Use smaller step inside smoothing knees (sqrt(x^2 + 1e-14) / sqrt(x^2 + 1e-12)).
                const double hp = (std::abs(vpk) < 0.02) ? 1e-8 : 1e-6;
                const double hgIp = 1e-6;
                const double hgIg = (std::abs(vgk - params.vgkCutoff) < 0.02) ? 1e-9 : 1e-6;

                const TriodeSample spPlus = evaluateKoren12AX7(vpk + hp, vgk, params);
                const TriodeSample spMinus = evaluateKoren12AX7(vpk - hp, vgk, params);
                const TriodeSample sgIpPlus = evaluateKoren12AX7(vpk, vgk + hgIp, params);
                const TriodeSample sgIpMinus = evaluateKoren12AX7(vpk, vgk - hgIp, params);
                const TriodeSample sgIgPlus = evaluateKoren12AX7(vpk, vgk + hgIg, params);
                const TriodeSample sgIgMinus = evaluateKoren12AX7(vpk, vgk - hgIg, params);

                const double fdDipDvpk = (spPlus.ip - spMinus.ip) / (2.0 * hp);
                const double fdDipDvgk = (sgIpPlus.ip - sgIpMinus.ip) / (2.0 * hgIp);
                const double fdDigDvgk = (sgIgPlus.ig - sgIgMinus.ig) / (2.0 * hgIg);

                assert(approxTol(s.dIp_dVpk, fdDipDvpk, 1e-10, 1e-7));
                assert(approxTol(s.dIp_dVgk, fdDipDvgk, 1e-10, 1e-7));
                assert(approxTol(s.dIg_dVgk, fdDigDvgk, 1e-10, 1e-7));

                const auto trackErr = [&](double a, double fd) {
                    const double scale = std::max(1.0, std::abs(fd));
                    maxRelOrAbsErr = std::max(maxRelOrAbsErr, std::abs(a - fd) / scale);
                };
                trackErr(s.dIp_dVpk, fdDipDvpk);
                trackErr(s.dIp_dVgk, fdDipDvgk);
                trackErr(s.dIg_dVgk, fdDigDvgk);
            }
        }
    }

    assert(maxRelOrAbsErr < 1e-7);
    std::cout << "Analytical vs FD Jacobian max normalized error: " << maxRelOrAbsErr << "\n";
}

void verifyStampJacobianVsFd(Triode12AX7Device& dev,
                             std::size_t dim,
                             const std::vector<double>& unknowns)
{
    NonlinearStamp stamp = dev.stamp();
    std::vector<double> f0(dim, 0.0);
    std::vector<double> j0(dim * dim, 0.0);
    assert(stamp.evaluate(stamp.context, unknowns, f0, j0));

    // Verify 3x3 Jacobian against finite differences of stamped residual.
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
    // Floating cathode in a 5-unknown system (P=3, G=1, K=4) with additive pre-seeded entries.
    {
        constexpr std::size_t dim = 5;
        Triode12AX7Device dev;
        assert(dev.bind(3, 1, 4, dim));
        NonlinearStamp stamp = dev.stamp();

        const std::vector<double> x{10.0, 2.4, -5.0, 195.0, 1.6}; // Vpk=193.4 V, Vgk=+0.8 V (grid conducts)
        std::vector<double> f{1.0, 2.0, 3.0, 4.0, 5.0};
        std::vector<double> j(dim * dim, 0.25);

        assert(stamp.evaluate(stamp.context, x, f, j));

        // Unbound indices (0 and 2) must remain untouched.
        assert(exactEqual(f[0], 1.0) && exactEqual(f[2], 3.0));
        // KCL conservation: added (Fp + Fg + Fk) == 0.
        const double dFp = f[3] - 4.0;
        const double dFg = f[1] - 2.0;
        const double dFk = f[4] - 5.0;
        assert(std::abs(dFp + dFg + dFk) < 1e-15);

        // Zero-seeded residual/Jacobian checks row/col sums and full FD consistency.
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
            assert(std::abs(rowSum) < 1e-14);
            assert(std::abs(colSum) < 1e-14);
        }
        verifyStampJacobianVsFd(dev, dim, x);
    }

    // kGroundIndex combinations and shared-terminal diode connection.
    {
        Triode12AX7Device groundedK;
        assert(groundedK.bind(0, 1, kGroundIndex, 2));
        verifyStampJacobianVsFd(groundedK, 2, {210.0, -1.2});

        Triode12AX7Device groundedG;
        assert(groundedG.bind(0, kGroundIndex, 1, 2));
        verifyStampJacobianVsFd(groundedG, 2, {180.0, 1.4});

        Triode12AX7Device groundedP;
        assert(groundedP.bind(kGroundIndex, 0, 1, 2));
        verifyStampJacobianVsFd(groundedP, 2, {0.5, 1.5});

        Triode12AX7Device diodeConnected;
        assert(diodeConnected.bind(0, 0, 1, 2));
        verifyStampJacobianVsFd(diodeConnected, 2, {12.0, 1.0});

        Triode12AX7Device allGrounded;
        assert(allGrounded.bind(kGroundIndex, kGroundIndex, kGroundIndex, 2));
        std::vector<double> f(2, 7.0);
        std::vector<double> j(4, 3.0);
        assert(allGrounded.stamp().evaluate(allGrounded.stamp().context, std::vector<double>{1.0, 2.0}, f, j));
        assert(exactEqual(f[0], 7.0) && exactEqual(f[1], 7.0));
        for (double entry : j)
            assert(exactEqual(entry, 3.0));
    }

    // Invalid bindings, dimension mismatches, non-finite inputs, and invalid params must return false
    // without mutating residual or jacobian.
    {
        Triode12AX7Device unbound;
        std::vector<double> x{100.0, -1.0, 0.0};
        std::vector<double> f{1.25, -2.5, 3.75};
        std::vector<double> j(9, 0.5);
        const auto fOrig = f;
        const auto jOrig = j;

        assert(!Triode12AX7Device::evaluateStamp(nullptr, x, f, j));
        assert(!unbound.stamp().evaluate(unbound.stamp().context, x, f, j));
        assert(f == fOrig && j == jOrig);

        Triode12AX7Device badIdx;
        assert(!badIdx.bind(3, 0, 1, 3));
        assert(!badIdx.stamp().evaluate(badIdx.stamp().context, x, f, j));
        assert(!badIdx.bind(0, 1, 2, 0));

        Koren12AX7Params badParam;
        badParam.kvb = 0.0;
        assert(!badIdx.bind(0, 1, 2, 3, badParam));
        badParam = Koren12AX7Params{};
        badParam.mu = -1.0;
        assert(!badIdx.bind(0, 1, 2, 3, badParam));
        badParam = Koren12AX7Params{};
        badParam.gmin = -1e-12;
        assert(!badIdx.bind(0, 1, 2, 3, badParam));
        badParam = Koren12AX7Params{};
        badParam.vgkCutoff = std::numeric_limits<double>::quiet_NaN();
        assert(!badIdx.bind(0, 1, 2, 3, badParam));

        Triode12AX7Device valid;
        assert(valid.bind(0, 1, 2, 3));
        NonlinearStamp st = valid.stamp();
        std::vector<double> fBad(2, 0.0);
        std::vector<double> jBad(8, 0.0);
        assert(!st.evaluate(st.context, std::vector<double>{1.0, 2.0}, f, j));
        assert(!st.evaluate(st.context, x, fBad, j));
        assert(!st.evaluate(st.context, x, f, jBad));
        assert(!st.evaluate(st.context, std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}, f, j));
        assert(!st.evaluate(st.context, std::vector<double>{100.0, std::numeric_limits<double>::infinity(), 0.0}, f, j));
        assert(!st.evaluate(st.context, std::vector<double>{1e250, 0.0, 0.0}, f, j));
        assert(!valid.bind(0, 1, 2, std::numeric_limits<std::size_t>::max()));
        assert(!st.evaluate(st.context, x, f, j));
        assert(f == fOrig && j == jOrig);
    }

    // Standalone evaluateKoren12AX7 NaN/Inf/invalid parameter containment.
    {
        const TriodeSample nanRes = evaluateKoren12AX7(std::numeric_limits<double>::quiet_NaN(), -1.0);
        assert(exactEqual(nanRes.ip, 0.0) && exactEqual(nanRes.ig, 0.0) &&
               exactEqual(nanRes.dIp_dVpk, 0.0) && exactEqual(nanRes.dIp_dVgk, 0.0) &&
               exactEqual(nanRes.dIg_dVgk, 0.0));

        Koren12AX7Params bad;
        bad.kp = 0.0;
        const TriodeSample badRes = evaluateKoren12AX7(200.0, -1.0, bad);
        assert(exactEqual(badRes.ip, 0.0) && exactEqual(badRes.ig, 0.0));
    }

    // Zero heap allocations in evaluateStamp.
    {
        Triode12AX7Device dev;
        assert(dev.bind(0, 1, 2, 3));
        NonlinearStamp st = dev.stamp();
        const std::array<double, 3> x{185.0, 0.4, 1.5};
        std::array<double, 3> f{};
        std::array<double, 9> j{};

        // Warm up once, then verify 10,000 stamp evaluations perform zero heap allocations.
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

bool solve3x3(std::array<double, 9> a, std::array<double, 3> b, std::array<double, 3>& x)
{
    for (std::size_t k = 0; k < 3; ++k) {
        std::size_t piv = k;
        for (std::size_t i = k + 1; i < 3; ++i) {
            if (std::abs(a[i * 3 + k]) > std::abs(a[piv * 3 + k]))
                piv = i;
        }
        if (std::abs(a[piv * 3 + k]) < 1e-18)
            return false;
        if (piv != k) {
            for (std::size_t c = k; c < 3; ++c)
                std::swap(a[k * 3 + c], a[piv * 3 + c]);
            std::swap(b[k], b[piv]);
        }
        for (std::size_t i = k + 1; i < 3; ++i) {
            const double factor = a[i * 3 + k] / a[k * 3 + k];
            for (std::size_t c = k; c < 3; ++c)
                a[i * 3 + c] -= factor * a[k * 3 + c];
            b[i] -= factor * b[k];
        }
    }
    for (std::size_t i = 3; i-- > 0;) {
        double sum = b[i];
        for (std::size_t c = i + 1; c < 3; ++c)
            sum -= a[i * 3 + c] * x[c];
        x[i] = sum / a[i * 3 + i];
    }
    return true;
}

std::string buildKorenSubcktText()
{
    return ".subckt TRIODE_12AX7_KOREN P G K PARAMS: mu=100.0 ex=1.4 kg1=1060.0 kp=600.0 kvb=300.0 rgi=2000.0 vg0=0.2 gmin=1e-12\n"
           ".func koren_u(vpk, vgk) { kp * (1.0/mu + vgk / sqrt(kvb + vpk*vpk)) }\n"
           ".func koren_sp(u) { u > 40.0 ? u : ln(1.0 + exp(max(-60.0, min(40.0, u)))) }\n"
           ".func koren_e1(vpk, vgk) { (vpk / kp) * koren_sp(koren_u(vpk, vgk)) }\n"
           ".func koren_e1p(e1) { 0.5 * (e1 + sqrt(e1*e1 + 1e-14)) }\n"
           ".func koren_vgp(vgk) { 0.5 * ((vgk - vg0) + sqrt((vgk - vg0)*(vgk - vg0) + 1e-12)) }\n"
           "Bp P K I = { (2.0/kg1) * pwr(koren_e1p(koren_e1(v(P,K), v(G,K))), ex) + gmin * v(P,K) }\n"
           "Bg G K I = { (1.0/rgi) * pwr(koren_vgp(v(G,K)), 1.5) + gmin * v(G,K) }\n"
           ".ends TRIODE_12AX7_KOREN\n";
}

void testSelfContainedNewtonLoadLineVsNgspice()
{
    // Common-cathode self-biased operating point: B+ = 300 V, Rp = 100k, Rk = 2.7k, Rg = 1M.
    constexpr double bPlus = 300.0;
    constexpr double gP = 1.0 / 100e3;
    constexpr double gG = 1.0 / 1e6;
    constexpr double gK = 1.0 / 2700.0;

    Triode12AX7Device triode;
    assert(triode.bind(0, 1, 2, 3));
    NonlinearStamp st = triode.stamp();

    std::array<double, 3> x{150.0, 0.0, 1.5};
    bool converged = false;
    for (int iter = 0; iter < 50; ++iter) {
        std::array<double, 3> f{gP * (x[0] - bPlus), gG * x[1], gK * x[2]};
        std::array<double, 9> j{
            gP, 0.0, 0.0,
            0.0, gG, 0.0,
            0.0, 0.0, gK,
        };
        assert(st.evaluate(st.context, x, f, j));
        const double maxRes = std::max({std::abs(f[0]), std::abs(f[1]), std::abs(f[2])});
        if (maxRes < 1e-12) {
            converged = true;
            break;
        }
        std::array<double, 3> negF{-f[0], -f[1], -f[2]};
        std::array<double, 3> delta{};
        assert(solve3x3(j, negF, delta));
        const double maxStep = std::max({std::abs(delta[0]), std::abs(delta[1]), std::abs(delta[2])});
        const double scale = (maxStep > 10.0) ? (10.0 / maxStep) : 1.0;
        for (std::size_t i = 0; i < 3; ++i)
            x[i] += scale * delta[i];
    }
    assert(converged);

    const SpiceTempNetlist netlistFile;
    const char* netlistPath = netlistFile.path();
    {
        std::ofstream cir(netlistPath);
        assert(cir.is_open());
        cir << "Tweaker40DSP 12AX7 load-line OP test\n"
            << ".options reltol=1e-10 abstol=1e-15\n"
            << buildKorenSubcktText()
            << "Vb bplus 0 DC 300\n"
            << "Rp bplus p 100k\n"
            << "Rg g 0 1Meg\n"
            << "Rk k 0 2.7k\n"
            << "X1 p g k TRIODE_12AX7_KOREN\n"
            << ".control\n"
            << "set width=240\n"
            << "set numdgt=12\n"
            << "op\n"
            << "print v(p) v(g) v(k)\n"
            << ".endc\n"
            << ".end\n";
    }

    FILE* pipe = popen((std::string("ngspice -b ") + netlistPath + " 2>&1").c_str(), "r");
    assert(pipe != nullptr);
    double spiceVp = 0.0;
    double spiceVg = 0.0;
    double spiceVk = 0.0;
    int parsedCount = 0;
    std::array<char, 512> lineBuf{};
    while (std::fgets(lineBuf.data(), static_cast<int>(lineBuf.size()), pipe) != nullptr) {
        const std::string line(lineBuf.data());
        std::istringstream iss(line);
        std::string name, eq;
        double val = 0.0;
        if ((iss >> name >> eq >> val) && eq == "=") {
            if (name == "v(p)") {
                spiceVp = val;
                ++parsedCount;
            } else if (name == "v(g)") {
                spiceVg = val;
                ++parsedCount;
            } else if (name == "v(k)") {
                spiceVk = val;
                ++parsedCount;
            }
        }
    }
    assert(pclose(pipe) == 0);
    assert(parsedCount == 3);

    const double errVp = std::abs(x[0] - spiceVp);
    const double errVg = std::abs(x[1] - spiceVg);
    const double errVk = std::abs(x[2] - spiceVk);
    std::cout << "Load-line OP vs ngspice: Vp=" << x[0] << " V (err=" << errVp
              << "), Vg=" << x[1] << " V (err=" << errVg
              << "), Vk=" << x[2] << " V (err=" << errVk << ")\n";
    assert(errVp < 1e-7 && errVg < 1e-7 && errVk < 1e-7);
}

struct NgspiceDcRow {
    double vp = 0.0;
    double vg = 0.0;
    double ip = 0.0;
    double ig = 0.0;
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
    return static_cast<bool>(iss >> vSweep >> out.vp >> out.vg >> out.ip >> out.ig);
}

void runNgspiceDcSweep(double vkVolts,
                       double vpStart,
                       double vpStop,
                       double vpStep,
                       double vgStart,
                       double vgStop,
                       double vgStep,
                       std::size_t expectedRows,
                       double& maxIpErrOut,
                       double& maxIgErrOut)
{
    const SpiceTempNetlist netlistFile;
    const char* netlistPath = netlistFile.path();
    {
        std::ofstream cir(netlistPath);
        assert(cir.is_open());
        cir << "Tweaker40DSP 12AX7 Koren DC curve comparison\n"
            // Default ngspice reltol=1e-3 leaves ~1e-5 A B-source branch-current residual at mA currents.
            << ".options reltol=1e-10 abstol=1e-15\n"
            << buildKorenSubcktText()
            << "Vp p 0 DC 0\n"
            << "Vg g 0 DC 0\n"
            << "Vk k 0 DC " << vkVolts << "\n"
            << "X1 p g k TRIODE_12AX7_KOREN\n"
            << ".dc Vp " << vpStart << " " << vpStop << " " << vpStep
            << " Vg " << vgStart << " " << vgStop << " " << vgStep << "\n"
            << ".control\n"
            << "set width=240\n"
            << "set numdgt=12\n"
            << "set nobreak\n"
            << "run\n"
            << "let vp_out = v(p)\n"
            << "let vg_out = v(g)\n"
            << "let ip_out = -i(Vp)\n"
            << "let ig_out = -i(Vg)\n"
            << "print vp_out vg_out ip_out ig_out\n"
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
    assert(rows.size() == expectedRows);

    for (const auto& row : rows) {
        const TriodeSample s = evaluateKoren12AX7(row.vp - vkVolts, row.vg - vkVolts);
        maxIpErrOut = std::max(maxIpErrOut, std::abs(s.ip - row.ip));
        maxIgErrOut = std::max(maxIgErrOut, std::abs(s.ig - row.ig));
    }
}

void testNgspiceDcCurveComparison()
{
    double maxIpErr = 0.0;
    double maxIgErr = 0.0;

    // 17 Vpk points [-50..350] x 15 Vgk points [-4..+3] = 255 points with grounded cathode.
    runNgspiceDcSweep(0.0, -50.0, 350.0, 25.0, -4.0, 3.0, 0.5, 255, maxIpErr, maxIgErr);
    // 9 Vp points [-48.5..351.5] x 8 Vg points [-2.5..+4.5] = 72 points with elevated cathode Vk = 1.5 V.
    runNgspiceDcSweep(1.5, -48.5, 351.5, 50.0, -2.5, 4.5, 1.0, 72, maxIpErr, maxIgErr);

    std::cout << "ngspice TRIODE_12AX7_KOREN DC comparison (327 points): maxIpErr="
              << maxIpErr << " A, maxIgErr=" << maxIgErr << " A\n";
    assert(maxIpErr < 1e-6);
    assert(maxIgErr < 1e-6);
}

void testReferenceConsistencyAndThroughput()
{
    const auto referenceEval = [](double vpk, double vgk, const Koren12AX7Params& p) -> TriodeSample {
        const double vpkSq = vpk * vpk;
        const double s2 = p.kvb + vpkSq;
        const double s = std::sqrt(s2);
        const double u = p.kp * (1.0 / p.mu + vgk / s);
        const double uClamped = std::max(-60.0, std::min(40.0, u));
        const double sp = (u > 40.0) ? u : std::log1p(std::exp(uClamped));
        const double dspDu = (u > 40.0) ? 1.0 : ((u < -60.0) ? 0.0 : (std::exp(u) / (1.0 + std::exp(u))));
        const double e1 = (vpk / p.kp) * sp;
        const double dE1_dVpk = sp / p.kp - dspDu * (vgk / s) * (vpkSq / s2);
        const double dE1_dVgk = dspDu * (vpk / s);
        const double rp = std::sqrt(e1 * e1 + 1e-14);
        const double e1Plus = 0.5 * (e1 + rp);
        const double e1PlusSafe = (e1 >= 0.0) ? e1Plus : (0.5 * 1e-14) / (rp - e1);
        const double dE1Plus_dE1 = e1PlusSafe / rp;
        const double ip = (2.0 / p.kg1) * std::pow(e1PlusSafe, p.ex) + p.gmin * vpk;
        const double dIp_dE1 = (2.0 * p.ex / p.kg1) * std::pow(e1PlusSafe, p.ex - 1.0) * dE1Plus_dE1;
        const double dg = vgk - p.vgkCutoff;
        const double rg = std::sqrt(dg * dg + 1e-12);
        const double vgPlus = (dg >= 0.0) ? 0.5 * (dg + rg) : (0.5 * 1e-12) / (rg - dg);
        const double sqrtVg = std::sqrt(vgPlus);
        return TriodeSample{
            ip,
            (vgPlus * sqrtVg) / p.rgi + p.gmin * vgk,
            dIp_dE1 * dE1_dVpk + p.gmin,
            dIp_dE1 * dE1_dVgk,
            (1.5 * sqrtVg / p.rgi) * (vgPlus / rg) + p.gmin,
        };
    };

    const std::array<Koren12AX7Params, 2> paramSets{{
        Koren12AX7Params{},
        Koren12AX7Params{95.0, 1.35, 1150.0, 550.0, 250.0, 1500.0, 0.15, 1e-11},
    }};
    double maxNormErr = 0.0;
    for (const auto& p : paramSets) {
        for (double vpk : {-50.0, -5.0, 0.0, 0.05, 5.0, 100.0, 250.0, 350.0}) {
            for (double vgk : {-12.0, -4.0, -1.5, -0.5, 0.0, 0.2, 1.0, 3.0}) {
                const TriodeSample actual = evaluateKoren12AX7(vpk, vgk, p);
                const TriodeSample ref = referenceEval(vpk, vgk, p);
                const auto checkField = [&](double a, double r) {
                    const double err = std::abs(a - r) / std::max(1.0, std::abs(r));
                    maxNormErr = std::max(maxNormErr, err);
                    assert(err <= 1e-14);
                };
                checkField(actual.ip, ref.ip);
                checkField(actual.ig, ref.ig);
                checkField(actual.dIp_dVpk, ref.dIp_dVpk);
                checkField(actual.dIp_dVgk, ref.dIp_dVgk);
                checkField(actual.dIg_dVgk, ref.dIg_dVgk);
            }
        }
    }

    constexpr int kIters = 500000;
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        const double vpk = 100.0 + 0.001 * static_cast<double>(i & 1023);
        const double vgk = -2.0 + 0.004 * static_cast<double>(i & 511);
        const TriodeSample s = evaluateKoren12AX7(vpk, vgk);
        sink += s.ip + s.dIp_dVgk;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double nsPerEval = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
    assert(std::isfinite(sink));
    std::cout << "12AX7 reference consistency maxNormErr=" << maxNormErr
              << ", throughput=" << nsPerEval << " ns/eval (sink=" << sink << ")\n";
}

} // namespace

int main()
{
    testAnalyticalJacobianAgainstFiniteDifferences();
    testDeviceStampingAndContainment();
    testSelfContainedNewtonLoadLineVsNgspice();
    testNgspiceDcCurveComparison();
    testReferenceConsistencyAndThroughput();
    std::cout << "All Triode12AX7 tests passed.\n";
    return 0;
}
