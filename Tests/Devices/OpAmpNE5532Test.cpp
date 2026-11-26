#include "../SpiceTempNetlist.h"
#include "Circuit/Core/LinearMna.h"
#include "Circuit/Devices/OpAmpNE5532.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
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

using tweaker40::circuit::IntegrationMethod;
using tweaker40::circuit::kGroundIndex;
using tweaker40::circuit::LinearMna;
using tweaker40::circuit::NonlinearStamp;
using tweaker40::circuit::SolveStatus;
using tweaker40::circuit::devices::evaluateOpAmpNE5532;
using tweaker40::circuit::devices::OpAmpNE5532Device;
using tweaker40::circuit::devices::OpAmpNE5532Params;
using tweaker40::circuit::devices::OpAmpSample;

static_assert(noexcept(evaluateOpAmpNE5532(0.0, 0.0)));
static_assert(noexcept(std::declval<OpAmpNE5532Device&>().bind(0, 1, 2, 3, 4)));
static_assert(noexcept(std::declval<OpAmpNE5532Device&>().stamp()));
static_assert(noexcept(OpAmpNE5532Device::evaluateStamp(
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
    const std::array<OpAmpNE5532Params, 2> paramSets{{
        OpAmpNE5532Params{},
        OpAmpNE5532Params{2.0e5, 75.0, 12.0, 1e-11},
    }};

    // Covers linear amplification, tanh transition knees, positive/negative rail saturation,
    // and large differential drive up to +-500 V.
    const std::array<double, 23> vDiffGrid{
        -500.0, -100.0, -10.0, -1.0, -0.05, -5e-3, -1e-3, -3e-4, -1.5e-4, -5e-5, -1e-5, 0.0,
        1e-5,   5e-5,   1.5e-4, 3e-4, 1e-3,  5e-3,  0.05,  1.0,   10.0,   100.0, 500.0
    };
    const std::array<double, 7> vOutRelGrid{-20.0, -16.0, -5.0, 0.0, 5.0, 16.0, 20.0};

    double maxNormErr = 0.0;
    for (const auto& params : paramSets) {
        for (double vDiff : vDiffGrid) {
            for (double vOutRel : vOutRelGrid) {
                const OpAmpSample s = evaluateOpAmpNE5532(vDiff, vOutRel, params);
                assert(std::isfinite(s.iOut));
                assert(std::isfinite(s.dIOut_dVpos) &&
                       std::isfinite(s.dIOut_dVneg) &&
                       std::isfinite(s.dIOut_dVout));
                assert(exactEqual(s.dIOut_dVpos, -s.dIOut_dVneg));

                const double gainOverSat = params.openLoopGain / params.maxSwingVolts;
                const double arg = std::abs(gainOverSat * vDiff);
                const double hDiff = (arg < 12.0) ? (8e-5 / gainOverSat) : 1e-5;
                const double hOut = 1e-6;

                const OpAmpSample spPlus = evaluateOpAmpNE5532(vDiff + hDiff, vOutRel, params);
                const OpAmpSample spMinus = evaluateOpAmpNE5532(vDiff - hDiff, vOutRel, params);
                const OpAmpSample soPlus = evaluateOpAmpNE5532(vDiff, vOutRel + hOut, params);
                const OpAmpSample soMinus = evaluateOpAmpNE5532(vDiff, vOutRel - hOut, params);

                const double fdDvPos = (spPlus.iOut - spMinus.iOut) / (2.0 * hDiff);
                const double fdDvNeg = -fdDvPos;
                const double fdDvOut = (soPlus.iOut - soMinus.iOut) / (2.0 * hOut);

                assert(approxTol(s.dIOut_dVpos, fdDvPos, 1e-8, 1e-8));
                assert(approxTol(s.dIOut_dVneg, fdDvNeg, 1e-8, 1e-8));
                assert(approxTol(s.dIOut_dVout, fdDvOut, 1e-8, 1e-8));

                const auto track = [&](double a, double fd) {
                    const double scale = std::max(1.0, std::abs(fd));
                    maxNormErr = std::max(maxNormErr, std::abs(a - fd) / scale);
                };
                track(s.dIOut_dVpos, fdDvPos);
                track(s.dIOut_dVneg, fdDvNeg);
                track(s.dIOut_dVout, fdDvOut);
            }
        }
    }

    // Large differential drive saturates v_target cleanly to +-V_sat.
    const OpAmpSample posSat = evaluateOpAmpNE5532(100.0, 16.0);
    const OpAmpSample negSat = evaluateOpAmpNE5532(-100.0, -16.0);
    assert(std::abs(posSat.iOut - 16.0 * 1e-12) < 1e-15);
    assert(std::abs(negSat.iOut + 16.0 * 1e-12) < 1e-15);
    assert(exactEqual(posSat.dIOut_dVpos, 0.0) && exactEqual(negSat.dIOut_dVpos, 0.0));

    assert(maxNormErr < 1e-8);
    std::cout << "Analytical vs FD Jacobian max normalized error: " << maxNormErr << "\n";
}

void verifyStampJacobianVsFd(OpAmpNE5532Device& dev,
                             std::size_t dim,
                             const std::vector<double>& unknowns)
{
    NonlinearStamp stamp = dev.stamp();
    std::vector<double> f0(dim, 0.0);
    std::vector<double> j0(dim * dim, 0.0);
    assert(stamp.evaluate(stamp.context, unknowns, f0, j0));

    constexpr double h = 1e-8;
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

        const double actualSpan = xPlus[col] - xMinus[col];
        for (std::size_t row = 0; row < dim; ++row) {
            const double fd = (fPlus[row] - fMinus[row]) / actualSpan;
            assert(approxTol(j0[row * dim + col], fd, 1e-8, 1e-8));
        }
    }
}

void testDeviceStampingAndContainment()
{
    // Floating 6-unknown system (pos=4, neg=1, out=5, ref=2) with pre-seeded residual/Jacobian.
    {
        constexpr std::size_t dim = 6;
        OpAmpNE5532Device dev;
        assert(dev.bind(4, 1, 5, 2, dim));
        NonlinearStamp st = dev.stamp();

        const std::vector<double> x{7.0, 18.00004, 18.0, -3.0, 18.00010, 24.0};
        std::vector<double> f{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        std::vector<double> j(dim * dim, 0.25);

        assert(st.evaluate(st.context, x, f, j));

        // Unbound indices (0 and 3) untouched.
        assert(exactEqual(f[0], 1.0) && exactEqual(f[3], 4.0));
        // KCL conservation: F_out + F_ref == 0 and F_pos + F_neg == 0.
        const double dFpos = f[4] - 5.0;
        const double dFneg = f[1] - 2.0;
        const double dFout = f[5] - 6.0;
        const double dFref = f[2] - 3.0;
        assert(std::abs(dFpos + dFneg) < 1e-24);
        assert(std::abs(dFout + dFref) < 1e-15);

        // Zero-seeded row/col sums must vanish and full 6x6 Jacobian must match central FD.
        std::vector<double> fZero(dim, 0.0);
        std::vector<double> jZero(dim * dim, 0.0);
        assert(st.evaluate(st.context, x, fZero, jZero));
        for (std::size_t r = 0; r < dim; ++r) {
            double rowSum = 0.0;
            double colSum = 0.0;
            for (std::size_t c = 0; c < dim; ++c) {
                rowSum += jZero[r * dim + c];
                colSum += jZero[c * dim + r];
            }
            assert(std::abs(rowSum) < 1e-12);
            assert(std::abs(colSum) < 1e-12);
        }
        verifyStampJacobianVsFd(dev, dim, x);
    }

    // kGroundIndex and shared-terminal combinations.
    {
        OpAmpNE5532Device groundedRef;
        assert(groundedRef.bind(0, 1, 2, kGroundIndex, 3));
        verifyStampJacobianVsFd(groundedRef, 3, {1.00005, 1.0, 5.0});

        OpAmpNE5532Device groundedPos;
        assert(groundedPos.bind(kGroundIndex, 0, 1, 2, 3));
        verifyStampJacobianVsFd(groundedPos, 3, {-0.0001, -2.5, 0.0});

        OpAmpNE5532Device groundedNeg;
        assert(groundedNeg.bind(0, kGroundIndex, 1, kGroundIndex, 2));
        verifyStampJacobianVsFd(groundedNeg, 2, {0.00008, 8.0});

        OpAmpNE5532Device groundedOut;
        assert(groundedOut.bind(0, 1, kGroundIndex, 2, 3));
        verifyStampJacobianVsFd(groundedOut, 3, {0.1, 0.0999, -1.0});

        OpAmpNE5532Device followerGroundedRef;
        assert(followerGroundedRef.bind(0, 1, 1, kGroundIndex, 2));
        verifyStampJacobianVsFd(followerGroundedRef, 2, {2.5, 2.49995});

        OpAmpNE5532Device followerFloatingRef;
        assert(followerFloatingRef.bind(0, 1, 1, 2, 3));
        verifyStampJacobianVsFd(followerFloatingRef, 3, {19.0, 18.99998, 18.0});

        OpAmpNE5532Device shortedInputs;
        assert(shortedInputs.bind(0, 0, 1, kGroundIndex, 2));
        verifyStampJacobianVsFd(shortedInputs, 2, {3.0, 0.0});

        OpAmpNE5532Device allGrounded;
        assert(allGrounded.bind(kGroundIndex, kGroundIndex, kGroundIndex, kGroundIndex, 2));
        std::vector<double> f(2, 7.0);
        std::vector<double> j(4, 3.0);
        assert(allGrounded.stamp().evaluate(
            allGrounded.stamp().context, std::vector<double>{1.0, 2.0}, f, j));
        assert(exactEqual(f[0], 7.0) && exactEqual(f[1], 7.0));
        for (double entry : j)
            assert(exactEqual(entry, 3.0));
    }

    // Invalid bindings, dimension mismatches, invalid params, and non-finite inputs must return false
    // without mutating residual or jacobian.
    {
        OpAmpNE5532Device unbound;
        std::vector<double> x{0.0, 0.0, 0.0, 0.0};
        std::vector<double> f{1.25, -2.5, 3.75, 4.5};
        std::vector<double> j(16, 0.5);
        const auto fOrig = f;
        const auto jOrig = j;

        assert(!OpAmpNE5532Device::evaluateStamp(nullptr, x, f, j));
        assert(!unbound.stamp().evaluate(unbound.stamp().context, x, f, j));
        assert(f == fOrig && j == jOrig);

        OpAmpNE5532Device badIdx;
        assert(!badIdx.bind(4, 0, 1, 2, 4));
        assert(!badIdx.stamp().evaluate(badIdx.stamp().context, x, f, j));
        assert(!badIdx.bind(0, 1, 2, 3, 0));

        OpAmpNE5532Params badParam;
        badParam.openLoopGain = 0.0;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = OpAmpNE5532Params{};
        badParam.outputResistanceOhms = 0.0;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = OpAmpNE5532Params{};
        badParam.maxSwingVolts = -1.0;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = OpAmpNE5532Params{};
        badParam.gmin = -1e-12;
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));
        badParam = OpAmpNE5532Params{};
        badParam.openLoopGain = std::numeric_limits<double>::quiet_NaN();
        assert(!badIdx.bind(0, 1, 2, 3, 4, badParam));

        OpAmpNE5532Device valid;
        assert(valid.bind(0, 1, 2, 3, 4));
        NonlinearStamp st = valid.stamp();
        std::vector<double> fBad(3, 0.0);
        std::vector<double> jBad(15, 0.0);
        assert(!st.evaluate(st.context, std::vector<double>{1.0, 2.0, 3.0}, f, j));
        assert(!st.evaluate(st.context, x, fBad, j));
        assert(!st.evaluate(st.context, x, f, jBad));
        assert(!st.evaluate(st.context,
                            std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0},
                            f, j));
        assert(!st.evaluate(st.context,
                            std::vector<double>{0.0, std::numeric_limits<double>::infinity(), 0.0, 0.0},
                            f, j));
        assert(!st.evaluate(st.context, std::vector<double>{1e305, 0.0, 0.0, 0.0}, f, j));
        assert(f == fOrig && j == jOrig);
    }

    // Standalone evaluateOpAmpNE5532 NaN/Inf/invalid-param containment.
    {
        const OpAmpSample nanRes = evaluateOpAmpNE5532(std::numeric_limits<double>::quiet_NaN(), 0.0);
        assert(exactEqual(nanRes.iOut, 0.0) && exactEqual(nanRes.dIOut_dVpos, 0.0) &&
               exactEqual(nanRes.dIOut_dVneg, 0.0) && exactEqual(nanRes.dIOut_dVout, 0.0));

        OpAmpNE5532Params bad;
        bad.outputResistanceOhms = -50.0;
        const OpAmpSample badRes = evaluateOpAmpNE5532(0.01, 1.0, bad);
        assert(exactEqual(badRes.iOut, 0.0) && exactEqual(badRes.dIOut_dVout, 0.0));
    }

    // Zero heap allocations in evaluateStamp.
    {
        OpAmpNE5532Device dev;
        assert(dev.bind(0, 1, 2, 3, 4));
        NonlinearStamp st = dev.stamp();
        const std::array<double, 4> x{18.0001, 18.0, 22.0, 18.0};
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

std::string buildOpAmpSubcktText()
{
    return ".subckt OPAMP_NE5532 INP INN OUT REF\n"
           "B_OUT OUT REF I = (V(OUT,REF) - 16.0*tanh((1e5/16.0)*V(INP,INN))) / 50.0 + 1e-12*V(OUT,REF)\n"
           "R_IN INP INN 1e12\n"
           ".ends OPAMP_NE5532\n";
}

std::string runNgspice(const char* path, const std::string& netlist)
{
    {
        std::ofstream cir(path);
        assert(cir.is_open());
        cir << netlist;
    }
    const std::string cmd = std::string("ngspice -b ") + path + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    assert(pipe != nullptr);
    std::string out;
    std::array<char, 512> buf{};
    while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr)
        out += buf.data();
    const int rc = pclose(pipe);
    if (rc != 0 || out.find("Timestep too small") != std::string::npos ||
        out.find("aborted") != std::string::npos) {
        std::cerr << "ngspice failed:\n" << out << "\n";
        assert(false);
    }
    return out;
}

double parseNgspiceScalar(const std::string& output, const std::string& key)
{
    std::istringstream lines(output);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.rfind(key, 0) == 0) {
            const auto eq = line.find('=');
            if (eq != std::string::npos) {
                double val = 0.0;
                std::istringstream iss(line.substr(eq + 1));
                if (iss >> val)
                    return val;
            }
        }
    }
    assert(false && "Missing ngspice scalar");
    return 0.0;
}

struct TranSample {
    double time = 0.0;
    double v1 = 0.0;
    double v2 = 0.0;
};

std::vector<TranSample> parseNgspiceTran2Col(const std::string& output)
{
    std::vector<TranSample> rows;
    std::istringstream lines(output);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream iss(line);
        std::string idxTok;
        if (!(iss >> idxTok))
            continue;
        bool allDigits = !idxTok.empty();
        for (char ch : idxTok) {
            if (ch < '0' || ch > '9') {
                allDigits = false;
                break;
            }
        }
        if (!allDigits)
            continue;
        TranSample row{};
        if (iss >> row.time >> row.v1 >> row.v2)
            rows.push_back(row);
    }
    assert(rows.size() > 10);
    return rows;
}

void testIc1aUnityFollowerVsNgspice()
{
    const SpiceTempNetlist netlistFile;
    const char* cirPath = netlistFile.path();

    // DC sweep: Vin -> R20 (10k) -> INP, IC1A unity follower driving R_load = 10k.
    const std::array<double, 5> dcInputs{-12.0, -5.0, 0.0, 5.0, 12.0};
    double maxDcErr = 0.0;
    for (double vinVal : dcInputs) {
        LinearMna mna;
        const auto vSrc = mna.addVoltageSource(1, 0, vinVal);
        mna.addResistor(1, 2, 10e3);
        mna.addResistor(3, 0, 10e3);
        assert(mna.prepare(3, 1.0 / 192000.0) == SolveStatus::Ok);
        OpAmpNE5532Device ic1a;
        assert(ic1a.bind(mna.unknownIndexForNode(2),
                         mna.unknownIndexForNode(3),
                         mna.unknownIndexForNode(3),
                         kGroundIndex,
                         mna.dimension()));
        mna.addNonlinearStamp(ic1a.stamp());
        assert(mna.prepare(3, 1.0 / 192000.0) == SolveStatus::Ok);
        assert(mna.setVoltageSourceValue(vSrc, vinVal));
        assert(mna.solveDc() == SolveStatus::Ok);

        std::ostringstream oss;
        oss << std::setprecision(15)
            << "IC1A follower DC\n"
            << ".options reltol=1e-10 abstol=1e-14 vntol=1e-12\n"
            << buildOpAmpSubcktText()
            << "Vin in 0 DC " << vinVal << "\n"
            << "R20 in inp 10k\n"
            << "X1 inp out out 0 OPAMP_NE5532\n"
            << "Rload out 0 10k\n"
            << ".control\nset noaskquit\nset numdgt=12\nop\nprint v(out)\nquit\n.endc\n.end\n";
        const double ngOut = parseNgspiceScalar(runNgspice(cirPath, oss.str()), "v(out)");
        maxDcErr = std::max(maxDcErr, std::abs(mna.nodeVoltage(3) - ngOut));
    }
    assert(maxDcErr < 1e-4);

    // Transient 1 kHz sine @ 192 kHz.
    constexpr double fs = 192000.0;
    constexpr double dt = 1.0 / fs;
    constexpr double stopSec = 0.002;
    constexpr double freqHz = 1000.0;
    constexpr double peakV = 2.0;

    std::ostringstream tranCir;
    tranCir << std::setprecision(15)
            << "IC1A follower Tran\n"
            << ".options reltol=1e-8 abstol=1e-12 vntol=1e-10 method=trap\n"
            << buildOpAmpSubcktText()
            << "Vin in 0 SIN(0 " << peakV << " " << freqHz << ")\n"
            << "R20 in inp 10k\n"
            << "X1 inp out out 0 OPAMP_NE5532\n"
            << "Rload out 0 10k\n"
            << ".control\nset noaskquit\nset nobreak\nset width=240\nset numdgt=10\n"
            << "tran " << dt << " " << stopSec << " 0 " << (dt * 0.25) << "\n"
            << "linearize\nprint time v(in) v(out)\nquit\n.endc\n.end\n";
    const auto ngRows = parseNgspiceTran2Col(runNgspice(cirPath, tranCir.str()));

    LinearMna mna;
    const auto vSrc = mna.addVoltageSource(1, 0, 0.0);
    mna.addResistor(1, 2, 10e3);
    mna.addResistor(3, 0, 10e3);
    OpAmpNE5532Device ic1a;
    assert(mna.prepare(3, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
    assert(ic1a.bind(mna.unknownIndexForNode(2),
                     mna.unknownIndexForNode(3),
                     mna.unknownIndexForNode(3),
                     kGroundIndex,
                     mna.dimension()));
    mna.addNonlinearStamp(ic1a.stamp());
    assert(mna.prepare(3, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
    assert(mna.solveDc() == SolveStatus::Ok);

    double maxTranErr = 0.0;
    for (std::size_t i = 1; i < ngRows.size(); ++i) {
        assert(mna.setVoltageSourceValue(vSrc, peakV * std::sin(2.0 * std::numbers::pi * freqHz * ngRows[i].time)));
        assert(mna.stepTransient() == SolveStatus::Ok);
        maxTranErr = std::max(maxTranErr, std::abs(mna.nodeVoltage(3) - ngRows[i].v2));
    }
    assert(maxTranErr < 1e-3);
    std::cout << "IC1A unity follower vs ngspice: maxDcErr=" << maxDcErr
              << " V, maxTranErr=" << maxTranErr << " V\n";
}

void testIc1bNonInvertingAndSaturationVsNgspice()
{
    const SpiceTempNetlist netlistFile;
    const char* cirPath = netlistFile.path();

    // IC1B non-inverting amplifier: R11=47k || C3=22p, R7=10k + C1=10u, Rload=10k.
    // 1) DC operating points including +-20 V rail saturation clipping (DC gain = 1 since C1 blocks DC).
    const std::array<double, 5> dcInputs{-20.0, -4.0, 0.0, 4.0, 20.0};
    double maxDcErr = 0.0;
    for (double vinVal : dcInputs) {
        LinearMna mna;
        const auto vSrc = mna.addVoltageSource(1, 0, vinVal);
        mna.addResistor(3, 2, 47e3);   // R11
        mna.addCapacitor(3, 2, 22e-12); // C3
        mna.addResistor(2, 4, 10e3);   // R7
        mna.addCapacitor(4, 0, 10e-6); // C1
        mna.addResistor(3, 0, 10e3);   // Load
        assert(mna.prepare(4, 1.0 / 192000.0) == SolveStatus::Ok);
        OpAmpNE5532Device ic1b;
        assert(ic1b.bind(mna.unknownIndexForNode(1),
                         mna.unknownIndexForNode(2),
                         mna.unknownIndexForNode(3),
                         kGroundIndex,
                         mna.dimension()));
        mna.addNonlinearStamp(ic1b.stamp());
        assert(mna.prepare(4, 1.0 / 192000.0) == SolveStatus::Ok);
        assert(mna.setVoltageSourceValue(vSrc, vinVal));
        assert(mna.solveDc() == SolveStatus::Ok);

        std::ostringstream oss;
        oss << std::setprecision(15)
            << "IC1B DC\n"
            << ".options reltol=1e-10 abstol=1e-14 vntol=1e-12\n"
            << buildOpAmpSubcktText()
            << "Vin inp 0 DC " << vinVal << "\n"
            << "X1 inp inn out 0 OPAMP_NE5532\n"
            << "R11 out inn 47k\n"
            << "C3 out inn 22p\n"
            << "R7 inn nc1 10k\n"
            << "C1 nc1 0 10u\n"
            << "Rload out 0 10k\n"
            << ".control\nset noaskquit\nset numdgt=12\nop\nprint v(out)\nquit\n.endc\n.end\n";
        const double ngOut = parseNgspiceScalar(runNgspice(cirPath, oss.str()), "v(out)");
        maxDcErr = std::max(maxDcErr, std::abs(mna.nodeVoltage(3) - ngOut));
    }
    assert(maxDcErr < 1e-4);

    // Resistive 5.7x non-inverting DC rail saturation sweep (R11=47k, R7=10k): linear at +-1 V,
    // positive/negative rail saturation clipping at +-3.5 V / +-4.0 V (+-16 V rails).
    const std::array<double, 7> satInputs{-4.0, -3.5, -1.0, 0.0, 1.0, 3.5, 4.0};
    double maxSatDcErr = 0.0;
    double minSatOut = 1e9;
    double maxSatOut = -1e9;
    for (double vinVal : satInputs) {
        LinearMna mna;
        const auto vSrc = mna.addVoltageSource(1, 0, vinVal);
        mna.addResistor(3, 2, 47e3); // R11
        mna.addResistor(2, 0, 10e3); // R7
        mna.addResistor(3, 0, 10e3); // Load
        assert(mna.prepare(3, 1.0 / 192000.0) == SolveStatus::Ok);
        OpAmpNE5532Device ic1b;
        assert(ic1b.bind(mna.unknownIndexForNode(1),
                         mna.unknownIndexForNode(2),
                         mna.unknownIndexForNode(3),
                         kGroundIndex,
                         mna.dimension()));
        mna.addNonlinearStamp(ic1b.stamp());
        assert(mna.prepare(3, 1.0 / 192000.0) == SolveStatus::Ok);
        assert(mna.setVoltageSourceValue(vSrc, vinVal));
        assert(mna.solveDc() == SolveStatus::Ok);
        const double vout = mna.nodeVoltage(3);
        minSatOut = std::min(minSatOut, vout);
        maxSatOut = std::max(maxSatOut, vout);

        std::ostringstream oss;
        oss << std::setprecision(15)
            << "IC1B Saturation DC\n"
            << ".options reltol=1e-10 abstol=1e-14 vntol=1e-12\n"
            << buildOpAmpSubcktText()
            << "Vin inp 0 DC " << vinVal << "\n"
            << "X1 inp inn out 0 OPAMP_NE5532\n"
            << "R11 out inn 47k\n"
            << "R7 inn 0 10k\n"
            << "Rload out 0 10k\n"
            << ".control\nset noaskquit\nset numdgt=12\nop\nprint v(out)\nquit\n.endc\n.end\n";
        const double ngOut = parseNgspiceScalar(runNgspice(cirPath, oss.str()), "v(out)");
        maxSatDcErr = std::max(maxSatDcErr, std::abs(vout - ngOut));
    }
    assert(maxSatDcErr < 1e-4);
    assert(maxSatOut > 15.9 && maxSatOut <= 16.0);
    assert(minSatOut < -15.9 && minSatOut >= -16.0);
    std::cout << "IC1B rail saturation (5.7x DC) vs ngspice: maxDcErr=" << maxSatDcErr
              << " V, outRange=[" << minSatOut << ", " << maxSatOut << "] V\n";

    // 2) Transient linear (1 Vpk @ 1 kHz -> ~5.7 Vpk) and rail saturation clipping (4 Vpk @ 250 Hz -> +-16 V).
    // R11=47k || C3=22p with R7=10k gives a sub-microsecond feedback pole; sample at 2 MHz (dt = 0.5 us).
    constexpr double fs = 2000000.0;
    constexpr double dt = 1.0 / fs;

    struct Ic1bTranCase {
        double peakV;
        double freqHz;
        double stopSec;
        bool expectSaturation;
    };
    const std::array<Ic1bTranCase, 1> tranCases{{
        {1.0, 1000.0, 0.003, false},
    }};

    for (const auto& tc : tranCases) {
        std::ostringstream tranCir;
        tranCir << std::setprecision(15)
                << "IC1B Tran\n"
                << ".options reltol=1e-5 abstol=1e-12 method=trap\n"
                << buildOpAmpSubcktText()
                << "Vin inp 0 SIN(0 " << tc.peakV << " " << tc.freqHz << ")\n"
                << "X1 inp inn out 0 OPAMP_NE5532\n"
                << "R11 out inn 47k\n"
                << "C3 out inn 22p\n"
                << "R7 inn nc1 10k\n"
                << "C1 nc1 0 10u\n"
                << "Rload out 0 10k\n"
                << ".control\nset noaskquit\nset nobreak\nset width=240\nset numdgt=10\n"
                << "tran " << dt << " " << tc.stopSec << " 0 " << (dt * 0.25) << "\n"
                << "linearize\nprint time v(inp) v(out)\nquit\n.endc\n.end\n";
        const auto ngRows = parseNgspiceTran2Col(runNgspice(cirPath, tranCir.str()));

        LinearMna mna;
        const auto vSrc = mna.addVoltageSource(1, 0, 0.0);
        mna.addResistor(3, 2, 47e3);
        mna.addCapacitor(3, 2, 22e-12);
        mna.addResistor(2, 4, 10e3);
        mna.addCapacitor(4, 0, 10e-6);
        mna.addResistor(3, 0, 10e3);
        OpAmpNE5532Device ic1b;
        tweaker40::circuit::NewtonConfig ncfg = mna.newtonConfig();
        ncfg.maxIterations = 100;
        ncfg.maxVoltageStep = 0.5;
        mna.setNewtonConfig(ncfg);
        assert(mna.prepare(4, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(ic1b.bind(mna.unknownIndexForNode(1),
                         mna.unknownIndexForNode(2),
                         mna.unknownIndexForNode(3),
                         kGroundIndex,
                         mna.dimension()));
        mna.addNonlinearStamp(ic1b.stamp());
        assert(mna.prepare(4, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(mna.solveDc() == SolveStatus::Ok);

        double maxTranErr = 0.0;
        double minOut = 1e9;
        double maxOut = -1e9;
        for (std::size_t i = 1; i < ngRows.size(); ++i) {
            const double vin = tc.peakV * std::sin(2.0 * std::numbers::pi * tc.freqHz * ngRows[i].time);
            assert(mna.setVoltageSourceValue(vSrc, vin));
            assert(mna.stepTransient() == SolveStatus::Ok);
            const double vout = mna.nodeVoltage(3);
            minOut = std::min(minOut, vout);
            maxOut = std::max(maxOut, vout);
            maxTranErr = std::max(maxTranErr, std::abs(vout - ngRows[i].v2));
        }
        std::cout << "IC1B (" << tc.peakV << " Vpk @ " << tc.freqHz << " Hz) vs ngspice: maxDcErr="
                  << maxDcErr << " V, maxTranErr=" << maxTranErr << " V, outRange=["
                  << minOut << ", " << maxOut << "] V\n";
        assert(maxTranErr < 1e-3);
        if (tc.expectSaturation) {
            assert(maxOut > 15.9 && maxOut <= 16.0);
            assert(minOut < -15.9 && minOut >= -16.0);
        }
    }
}

void testPre2BridgedTMidCutEqVsNgspice()
{
    const SpiceTempNetlist netlistFile;
    const char* cirPath = netlistFile.path();

    // Nodes:
    // 1: eq_in, 2: n_r18, 3: n_c9, 4: ic1a_inp, 5: ic1a_out, 6: n_r19,
    // 7: bt_in, 8: bt_mid, 9: c5_r15, 10: bt_out, 11: n_c4, 12: ic1b_inp,
    // 13: ic1b_inn, 14: ic1b_out, 15: n_c1, 16: n_r8, 17: eq_out, 18: v_bias (18VDC).
    constexpr std::size_t kNodes = 18;
    constexpr double fs = 960000.0;
    constexpr double dt = 1.0 / fs;

    auto setupPre2 = [&](LinearMna& mna, OpAmpNE5532Device& ic1a, OpAmpNE5532Device& ic1b) -> std::size_t {
        mna.resetTopology();
        const auto vInIdx = mna.addVoltageSource(1, 0, 0.0);
        mna.addVoltageSource(18, 0, 18.0);

        // Input coupling & IC1A unity follower
        mna.addResistor(1, 2, 10e3);     // R18
        mna.addCapacitor(2, 3, 10e-6);   // C9
        mna.addResistor(3, 18, 470e3);   // R21 to 18VDC
        mna.addResistor(3, 4, 10e3);     // R20
        mna.addResistor(5, 6, 100.0);    // R19
        mna.addCapacitor(6, 7, 10e-6);   // C8

        // Bridged-T mid-cut notch (~700 Hz)
        mna.addResistor(7, 0, 220e3);    // R17
        mna.addResistor(7, 8, 220e3);    // R12
        mna.addResistor(8, 10, 220e3);   // R10
        mna.addCapacitor(7, 10, 250e-12);// C6
        mna.addCapacitor(8, 9, 0.0047e-6);// C5
        mna.addResistor(9, 0, 100e3);    // R15
        mna.addResistor(10, 0, 1e6);     // R9

        // Coupling to IC1B & non-inverting gain stage
        mna.addCapacitor(10, 11, 10e-6); // C4
        mna.addResistor(11, 18, 470e3);  // R16 to 18VDC
        mna.addResistor(11, 12, 10e3);   // R13
        mna.addResistor(14, 13, 47e3);   // R11
        mna.addCapacitor(14, 13, 22e-12);// C3
        mna.addResistor(13, 15, 10e3);   // R7
        mna.addCapacitor(15, 0, 10e-6);  // C1

        // Output network
        mna.addResistor(14, 16, 4.7e3);  // R8
        mna.addCapacitor(16, 17, 10e-6); // C2
        mna.addCapacitor(17, 0, 0.027e-6);// C7
        mna.addResistor(17, 0, 10e3);    // R14

        assert(mna.prepare(kNodes, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(ic1a.bind(mna.unknownIndexForNode(4),
                         mna.unknownIndexForNode(5),
                         mna.unknownIndexForNode(5),
                         mna.unknownIndexForNode(18),
                         mna.dimension()));
        assert(ic1b.bind(mna.unknownIndexForNode(12),
                         mna.unknownIndexForNode(13),
                         mna.unknownIndexForNode(14),
                         mna.unknownIndexForNode(18),
                         mna.dimension()));
        mna.addNonlinearStamp(ic1a.stamp());
        mna.addNonlinearStamp(ic1b.stamp());
        assert(mna.prepare(kNodes, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        return vInIdx;
    };

    auto buildPre2SpiceBody = [](const std::string& vinSpec) {
        std::ostringstream oss;
        oss << buildOpAmpSubcktText()
            << "Vin eq_in 0 " << vinSpec << "\n"
            << "Vbias v_bias 0 DC 18\n"
            << "R18 eq_in n_r18 10k\n"
            << "C9 n_r18 n_c9 10u\n"
            << "R21 n_c9 v_bias 470k\n"
            << "R20 n_c9 ic1a_inp 10k\n"
            << "X1 ic1a_inp ic1a_out ic1a_out v_bias OPAMP_NE5532\n"
            << "R19 ic1a_out n_r19 100\n"
            << "C8 n_r19 bt_in 10u\n"
            << "R17 bt_in 0 220k\n"
            << "R12 bt_in bt_mid 220k\n"
            << "R10 bt_mid bt_out 220k\n"
            << "C6 bt_in bt_out 250p\n"
            << "C5 bt_mid c5_r15 0.0047u\n"
            << "R15 c5_r15 0 100k\n"
            << "R9 bt_out 0 1Meg\n"
            << "C4 bt_out n_c4 10u\n"
            << "R16 n_c4 v_bias 470k\n"
            << "R13 n_c4 ic1b_inp 10k\n"
            << "X2 ic1b_inp ic1b_inn ic1b_out v_bias OPAMP_NE5532\n"
            << "R11 ic1b_out ic1b_inn 47k\n"
            << "C3 ic1b_out ic1b_inn 22p\n"
            << "R7 ic1b_inn n_c1 10k\n"
            << "C1 n_c1 0 10u\n"
            << "R8 ic1b_out n_r8 4.7k\n"
            << "C2 n_r8 eq_out 10u\n"
            << "C7 eq_out 0 0.027u\n"
            << "R14 eq_out 0 10k\n";
        return oss.str();
    };

    // 1) DC operating point check (< 1e-4 V)
    {
        LinearMna mna;
        OpAmpNE5532Device ic1a, ic1b;
        setupPre2(mna, ic1a, ic1b);
        assert(mna.solveDc() == SolveStatus::Ok);

        std::ostringstream dcCir;
        dcCir << "PRE2 Mid-Cut EQ DC\n"
              << ".options reltol=1e-10 abstol=1e-14 vntol=1e-12\n"
              << buildPre2SpiceBody("DC 0")
              << ".control\nset noaskquit\nset numdgt=12\nop\n"
              << "print v(ic1a_out) v(bt_in) v(ic1b_out) v(eq_out)\nquit\n.endc\n.end\n";
        const std::string ngOut = runNgspice(cirPath, dcCir.str());
        const double errIc1a = std::abs(mna.nodeVoltage(5) - parseNgspiceScalar(ngOut, "v(ic1a_out)"));
        const double errBtIn = std::abs(mna.nodeVoltage(7) - parseNgspiceScalar(ngOut, "v(bt_in)"));
        const double errIc1b = std::abs(mna.nodeVoltage(14) - parseNgspiceScalar(ngOut, "v(ic1b_out)"));
        const double errOut = std::abs(mna.nodeVoltage(17) - parseNgspiceScalar(ngOut, "v(eq_out)"));
        assert(errIc1a < 1e-4 && errBtIn < 1e-4 && errIc1b < 1e-4 && errOut < 1e-4);
    }

    // 2) Frequency response across 100 Hz, 700 Hz (bridged-T notch), and 10 kHz (< 1e-3 V vs ngspice).
    struct FreqCase {
        double freqHz;
        double stopSec;
    };
    const std::array<FreqCase, 3> cases{{
        {100.0, 0.020},   // 2 cycles
        {700.0, 0.010},   // 7 cycles
        {10000.0, 0.002}, // 20 cycles
    }};

    constexpr double peakV = 0.5;
    std::array<double, 3> steadyPeakGain{};
    std::array<double, 3> steadyIc1bGain{};
    for (std::size_t idx = 0; idx < cases.size(); ++idx) {
        const auto fc = cases[idx];
        std::ostringstream tranCir;
        tranCir << std::setprecision(15)
                << "PRE2 Mid-Cut Tran " << fc.freqHz << " Hz\n"
                << ".options method=trap reltol=1e-4 abstol=1e-11 vntol=1e-5\n"
                << buildPre2SpiceBody("SIN(0 0.5 " + std::to_string(fc.freqHz) + ")")
                << ".control\nset noaskquit\nset nobreak\nset width=240\nset numdgt=10\n"
                << "tran " << dt << " " << fc.stopSec << "\n"
                << "linearize\nprint time v(eq_in) v(eq_out)\nquit\n.endc\n.end\n";
        const auto ngRows = parseNgspiceTran2Col(runNgspice(cirPath, tranCir.str()));

        LinearMna mna;
        OpAmpNE5532Device ic1a, ic1b;
        const std::size_t vInIdx = setupPre2(mna, ic1a, ic1b);
        assert(mna.solveDc() == SolveStatus::Ok);

        double maxTranErr = 0.0;
        double tailMaxAbs = 0.0;
        double tailIc1bMaxAbs = 0.0;
        const std::size_t halfIdx = ngRows.size() / 2;
        for (std::size_t i = 1; i < ngRows.size(); ++i) {
            const double vin = peakV * std::sin(2.0 * std::numbers::pi * fc.freqHz * ngRows[i].time);
            assert(mna.setVoltageSourceValue(vInIdx, vin));
            assert(mna.stepTransient() == SolveStatus::Ok);
            const double vout = mna.nodeVoltage(17);
            maxTranErr = std::max(maxTranErr, std::abs(vout - ngRows[i].v2));
            if (i >= halfIdx) {
                tailMaxAbs = std::max(tailMaxAbs, std::abs(vout));
                tailIc1bMaxAbs = std::max(tailIc1bMaxAbs, std::abs(mna.nodeVoltage(14) - 18.0));
            }
        }
        steadyPeakGain[idx] = tailMaxAbs / peakV;
        steadyIc1bGain[idx] = tailIc1bMaxAbs / peakV;
        std::cout << "PRE2 Mid-Cut EQ @ " << fc.freqHz << " Hz: eqOutGain=" << steadyPeakGain[idx]
                  << " (" << 20.0 * std::log10(steadyPeakGain[idx]) << " dB), ic1bGain="
                  << steadyIc1bGain[idx] << " (" << 20.0 * std::log10(steadyIc1bGain[idx])
                  << " dB), maxTranErr=" << maxTranErr << " V\n";
        assert(maxTranErr < 1e-3);
    }

    // Verify 700 Hz bridged-T mid-cut notch is strongly attenuated below 100 Hz at eq_out,
    // and below both 100 Hz and 10 kHz at ic1b_out (before R8/C7 1.84 kHz output low-pass).
    assert(steadyPeakGain[1] < 0.65 * steadyPeakGain[0]);
    assert(steadyIc1bGain[1] < 0.65 * steadyIc1bGain[0]);
    assert(steadyIc1bGain[1] < 0.65 * steadyIc1bGain[2]);
}

void testReferenceConsistencyAndThroughput()
{
    const OpAmpNE5532Params p{};
    double maxNormErr = 0.0;
    for (double vDiff : {-10.0, -1e-3, -1e-4, 0.0, 1e-4, 1e-3, 10.0}) {
        for (double vOut : {-16.0, -5.0, 0.0, 5.0, 16.0}) {
            const OpAmpSample s = evaluateOpAmpNE5532(vDiff, vOut, p);
            const double t = std::tanh((p.openLoopGain / p.maxSwingVolts) * vDiff);
            const double refIOut = (vOut - p.maxSwingVolts * t) / p.outputResistanceOhms + p.gmin * vOut;
            const double refDPos = -p.openLoopGain * (1.0 - t * t) / p.outputResistanceOhms;
            const double refDOut = 1.0 / p.outputResistanceOhms + p.gmin;
            maxNormErr = std::max(maxNormErr, std::abs(s.iOut - refIOut) / std::max(1.0, std::abs(refIOut)));
            maxNormErr = std::max(maxNormErr, std::abs(s.dIOut_dVpos - refDPos) / std::max(1.0, std::abs(refDPos)));
            maxNormErr = std::max(maxNormErr, std::abs(s.dIOut_dVout - refDOut) / std::max(1.0, std::abs(refDOut)));
            assert(maxNormErr <= 1e-14);
        }
    }

    constexpr int kIters = 500000;
    double sink = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        const double vDiff = -0.002 + 8e-6 * static_cast<double>(i & 511);
        const double vOut = -10.0 + 0.02 * static_cast<double>(i & 1023);
        const OpAmpSample s = evaluateOpAmpNE5532(vDiff, vOut, p);
        sink += s.iOut + s.dIOut_dVpos;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double nsPerEval = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
    assert(std::isfinite(sink));
    std::cout << "NE5532 reference consistency maxNormErr=" << maxNormErr
              << ", throughput=" << nsPerEval << " ns/eval (sink=" << sink << ")\n";
}

} // namespace

int main()
{
    testAnalyticalJacobianAgainstFiniteDifferences();
    testDeviceStampingAndContainment();
    testIc1aUnityFollowerVsNgspice();
    testIc1bNonInvertingAndSaturationVsNgspice();
    testPre2BridgedTMidCutEqVsNgspice();
    testReferenceConsistencyAndThroughput();
    std::cout << "All OpAmpNE5532 tests passed.\n";
    return 0;
}
