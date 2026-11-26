#include "../SpiceTempNetlist.h"
#include "Circuit/Core/LinearMna.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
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
using tweaker40::circuit::LinearMna;
using tweaker40::circuit::NewtonConfig;
using tweaker40::circuit::NonlinearStamp;
using tweaker40::circuit::SolveStatus;

bool approxEqual(double a, double b, double tol)
{
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

bool exactEqual(double a, double b)
{
    return std::isfinite(a) && std::isfinite(b) && !(a < b) && !(b < a);
}

void testDcDividerAndMultiLoop()
{
    // Divider: V1 = 10 V (1->0), R1 = 2 kOhm (1->2), R2 = 3 kOhm (2->0).
    LinearMna divider;
    const auto v1 = divider.addVoltageSource(1, 0, 10.0);
    divider.addResistor(1, 2, 2000.0);
    divider.addResistor(2, 0, 3000.0);

    assert(divider.prepare(2, 1e-4) == SolveStatus::Ok);
    assert(divider.dimension() == 3);
    assert(divider.unknownIndexForNode(0) == LinearMna::kInvalidIndex);
    assert(divider.unknownIndexForNode(1) == 0);
    assert(divider.unknownIndexForNode(2) == 1);
    assert(divider.unknownIndexForVoltageSource(v1) == 2);

    assert(divider.solveDc() == SolveStatus::Ok);
    assert(approxEqual(divider.nodeVoltage(0), 0.0, 1e-15));
    assert(approxEqual(divider.nodeVoltage(1), 10.0, 1e-12));
    assert(approxEqual(divider.nodeVoltage(2), 6.0, 1e-12));
    assert(approxEqual(divider.voltageSourceCurrent(v1), -0.002, 1e-12));

    // Multi-loop network with grounded V1, floating V2, and current source I1:
    // V1 = 12 V (1->0), R1 = 1k (1->2), R2 = 2k (2->0), V2 = 3 V (2->3), R3 = 3k (3->0), I1 = 1 mA (0->3).
    LinearMna multi;
    const auto mV1 = multi.addVoltageSource(1, 0, 12.0);
    const auto mV2 = multi.addVoltageSource(2, 3, 3.0);
    multi.addResistor(1, 2, 1000.0);
    multi.addResistor(2, 0, 2000.0);
    multi.addResistor(3, 0, 3000.0);
    multi.addCurrentSource(0, 3, 0.001);

    assert(multi.prepare(3, 1e-4) == SolveStatus::Ok);
    assert(multi.dimension() == 5);
    assert(multi.solveDc() == SolveStatus::Ok);
    assert(approxEqual(multi.nodeVoltage(1), 12.0, 1e-12));
    assert(approxEqual(multi.nodeVoltage(2), 84.0 / 11.0, 1e-12));
    assert(approxEqual(multi.nodeVoltage(3), 51.0 / 11.0, 1e-12));
    assert(approxEqual(multi.voltageSourceCurrent(mV1), -48.0 / 11000.0, 1e-12));
    assert(approxEqual(multi.voltageSourceCurrent(mV2), 6.0 / 11000.0, 1e-12));
}

void testRcLowPassStepAndSine()
{
    constexpr double r = 1000.0;
    constexpr double c = 1e-6;
    constexpr double tau = r * c;

    for (IntegrationMethod method : {IntegrationMethod::BackwardEuler, IntegrationMethod::Trapezoidal}) {
        constexpr double dt = 2e-7;
        constexpr int steps = 15000; // 3 ms (3 * tau)
        LinearMna lp;
        const auto vin = lp.addVoltageSource(1, 0, 0.0);
        lp.addResistor(1, 2, r);
        lp.addCapacitor(2, 0, c);
        assert(lp.prepare(2, dt, method) == SolveStatus::Ok);
        assert(lp.solveDc() == SolveStatus::Ok);
        assert(lp.setVoltageSourceValue(vin, 5.0));

        double maxErr = 0.0;
        for (int n = 1; n <= steps; ++n) {
            assert(lp.stepTransient() == SolveStatus::Ok);
            const double t = n * dt;
            const double exact = 5.0 * (1.0 - std::exp(-t / tau));
            maxErr = std::max(maxErr, std::abs(lp.nodeVoltage(2) - exact));
        }
        assert(maxErr < 1e-3);
    }

    // Sine transient from zero state with exact homogeneous + steady-state analytic solution.
    {
        constexpr double dt = 5e-6;
        constexpr int steps = 2000; // 10 ms
        constexpr double amp = 2.0;
        constexpr double freq = 500.0;
        const double omega = 2.0 * std::numbers::pi * freq;
        const double wTau = omega * tau;
        const double phi = std::atan(wTau);
        const double mag = amp / std::sqrt(1.0 + wTau * wTau);
        const double transCoeff = amp * wTau / (1.0 + wTau * wTau);

        LinearMna lp;
        const auto vin = lp.addVoltageSource(1, 0, 0.0);
        lp.addResistor(1, 2, r);
        lp.addCapacitor(2, 0, c);
        assert(lp.prepare(2, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(lp.solveDc() == SolveStatus::Ok);

        double maxErr = 0.0;
        for (int n = 1; n <= steps; ++n) {
            const double t = n * dt;
            assert(lp.setVoltageSourceValue(vin, amp * std::sin(omega * t)));
            assert(lp.stepTransient() == SolveStatus::Ok);
            const double exact = mag * std::sin(omega * t - phi) + transCoeff * std::exp(-t / tau);
            maxErr = std::max(maxErr, std::abs(lp.nodeVoltage(2) - exact));
        }
        assert(maxErr < 1e-4);
    }
}

void testRcHighPassStepAndSine()
{
    constexpr double r = 1000.0;
    constexpr double c = 1e-6;
    constexpr double tau = r * c;

    for (IntegrationMethod method : {IntegrationMethod::BackwardEuler, IntegrationMethod::Trapezoidal}) {
        constexpr double dt = 2e-7;
        constexpr int steps = 15000; // 3 ms
        LinearMna hp;
        const auto vin = hp.addVoltageSource(1, 0, 0.0);
        hp.addCapacitor(1, 2, c);
        hp.addResistor(2, 0, r);
        assert(hp.prepare(2, dt, method) == SolveStatus::Ok);
        assert(hp.solveDc() == SolveStatus::Ok);
        assert(hp.setVoltageSourceValue(vin, 5.0));

        double maxErr = 0.0;
        for (int n = 1; n <= steps; ++n) {
            assert(hp.stepTransient() == SolveStatus::Ok);
            const double t = n * dt;
            const double exact = 5.0 * std::exp(-t / tau);
            maxErr = std::max(maxErr, std::abs(hp.nodeVoltage(2) - exact));
        }
        assert(maxErr < 1e-3);
    }

    // Sine transient from zero state with exact analytic solution.
    {
        constexpr double dt = 5e-6;
        constexpr int steps = 2000;
        constexpr double amp = 2.0;
        constexpr double freq = 500.0;
        const double omega = 2.0 * std::numbers::pi * freq;
        const double wTau = omega * tau;
        const double phi = std::atan(wTau);
        const double hpMag = amp * wTau / std::sqrt(1.0 + wTau * wTau);
        const double transCoeff = amp * wTau / (1.0 + wTau * wTau);

        LinearMna hp;
        const auto vin = hp.addVoltageSource(1, 0, 0.0);
        hp.addCapacitor(1, 2, c);
        hp.addResistor(2, 0, r);
        assert(hp.prepare(2, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(hp.solveDc() == SolveStatus::Ok);

        double maxErr = 0.0;
        for (int n = 1; n <= steps; ++n) {
            const double t = n * dt;
            assert(hp.setVoltageSourceValue(vin, amp * std::sin(omega * t)));
            assert(hp.stepTransient() == SolveStatus::Ok);
            const double exact = hpMag * std::cos(omega * t - phi) - transCoeff * std::exp(-t / tau);
            maxErr = std::max(maxErr, std::abs(hp.nodeVoltage(2) - exact));
        }
        assert(maxErr < 1e-4);
    }
}

struct NgspiceRow {
    double time = 0.0;
    double vIn = 0.0;
    double vLp = 0.0;
    double vHp = 0.0;
};

bool parseNgspiceRow(const std::string& line, NgspiceRow& out)
{
    std::istringstream iss(line);
    std::string idxToken;
    if (!(iss >> idxToken))
        return false;
    for (char ch : idxToken) {
        if (ch < '0' || ch > '9')
            return false;
    }
    return static_cast<bool>(iss >> out.time >> out.vIn >> out.vLp >> out.vHp);
}

void testNgspiceRcComparison()
{
    const SpiceTempNetlist netlistFile;
    const char* netlistPath = netlistFile.path();

    {
        std::ofstream cir(netlistPath);
        assert(cir.is_open());
        cir << "Tweaker40DSP Wave 1 RC comparison\n"
            << "V1 in 0 SIN(0 2 500)\n"
            << "R1 in lp 1k\n"
            << "C1 lp 0 1u\n"
            << "C2 in hp 1u\n"
            << "R2 hp 0 1k\n"
            << ".tran 5u 6m\n"
            << ".print tran v(in) v(lp) v(hp)\n"
            << ".end\n";
    }

    FILE* pipe = popen((std::string("ngspice -b ") + netlistPath + " 2>&1").c_str(), "r");
    assert(pipe != nullptr);

    std::vector<NgspiceRow> rows;
    std::array<char, 512> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        NgspiceRow row{};
        if (parseNgspiceRow(buffer.data(), row))
            rows.push_back(row);
    }
    const int exitCode = pclose(pipe);
    assert(exitCode == 0);
    assert(rows.size() > 100);

    // Circuit nodes: 1 = in, 2 = lp, 3 = hp.
    LinearMna rc;
    const auto vin = rc.addVoltageSource(1, 0, 0.0);
    rc.addResistor(1, 2, 1000.0);
    rc.addCapacitor(2, 0, 1e-6);
    rc.addCapacitor(1, 3, 1e-6);
    rc.addResistor(3, 0, 1000.0);
    assert(rc.prepare(3, 5e-6, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);

    const double omega = 2.0 * std::numbers::pi * 500.0;
    assert(rc.setVoltageSourceValue(vin, 2.0 * std::sin(omega * rows[0].time)));
    assert(rc.solveDc() == SolveStatus::Ok);

    double maxErrLp = std::abs(rc.nodeVoltage(2) - rows[0].vLp);
    double maxErrHp = std::abs(rc.nodeVoltage(3) - rows[0].vHp);

    for (std::size_t i = 1; i < rows.size(); ++i) {
        const double dt = rows[i].time - rows[i - 1].time;
        assert(dt > 0.0);
        assert(rc.setVoltageSourceValue(vin, 2.0 * std::sin(omega * rows[i].time)));
        assert(rc.stepTransient(dt) == SolveStatus::Ok);
        maxErrLp = std::max(maxErrLp, std::abs(rc.nodeVoltage(2) - rows[i].vLp));
        maxErrHp = std::max(maxErrHp, std::abs(rc.nodeVoltage(3) - rows[i].vHp));
    }

    std::cout << "ngspice comparison (" << rows.size() << " points): maxErrLp=" << maxErrLp
              << " V, maxErrHp=" << maxErrHp << " V\n";
    assert(maxErrLp < 1e-3);
    assert(maxErrHp < 1e-3);
}

void testSingularityAndContainment()
{
    // Unprepared solver returns InvalidTopology and finite zero fallback.
    {
        LinearMna uninit;
        assert(uninit.solveDc() == SolveStatus::InvalidTopology);
        assert(uninit.stepTransient() == SolveStatus::InvalidTopology);
        assert(exactEqual(uninit.nodeVoltage(1), 0.0));
    }

    // Invalid parameters during prepare.
    {
        LinearMna bad;
        assert(bad.prepare(0, 1e-4) == SolveStatus::InvalidTopology);
        assert(bad.prepare(1, 0.0) == SolveStatus::InvalidTopology);
        assert(bad.prepare(1, std::numeric_limits<double>::quiet_NaN()) == SolveStatus::NonFinite);

        bad.resetTopology();
        bad.addResistor(1, 0, -10.0);
        assert(bad.prepare(1, 1e-4) == SolveStatus::InvalidTopology);

        bad.resetTopology();
        bad.addCapacitor(1, 0, 0.0);
        assert(bad.prepare(1, 1e-4) == SolveStatus::InvalidTopology);

        bad.resetTopology();
        bad.addResistor(1, 5, 1000.0);
        assert(bad.prepare(2, 1e-4) == SolveStatus::InvalidTopology);

        bad.resetTopology();
        bad.addResistor(1, 0, std::numeric_limits<double>::infinity());
        assert(bad.prepare(1, 1e-4) == SolveStatus::NonFinite);
    }

    // Floating sub-network -> Singular, finite output.
    {
        LinearMna floating;
        floating.addVoltageSource(1, 0, 5.0);
        floating.addResistor(1, 0, 1000.0);
        floating.addResistor(2, 3, 3300.0); // Nodes 2 and 3 have no ground path.
        assert(floating.prepare(3, 1e-4) == SolveStatus::Ok);
        assert(floating.solveDc() == SolveStatus::Singular);
        for (double x : floating.unknowns())
            assert(std::isfinite(x));
    }

    // Conflicting parallel voltage sources -> Singular.
    {
        LinearMna parallelVs;
        parallelVs.addVoltageSource(1, 0, 5.0);
        parallelVs.addVoltageSource(1, 0, 10.0);
        assert(parallelVs.prepare(1, 1e-4) == SolveStatus::Ok);
        assert(parallelVs.solveDc() == SolveStatus::Singular);
        assert(std::isfinite(parallelVs.nodeVoltage(1)));
    }

    // Shorted voltage source -> Singular.
    {
        LinearMna shortedVs;
        shortedVs.addVoltageSource(1, 1, 5.0);
        shortedVs.addResistor(1, 0, 1000.0);
        assert(shortedVs.prepare(1, 1e-4) == SolveStatus::Ok);
        assert(shortedVs.solveDc() == SolveStatus::Singular);
        assert(std::isfinite(shortedVs.nodeVoltage(1)));
    }

    // Capacitor-only floating node at DC -> Singular.
    {
        LinearMna capOnly;
        capOnly.addVoltageSource(1, 0, 5.0);
        capOnly.addCapacitor(1, 2, 1e-6);
        assert(capOnly.prepare(2, 1e-4) == SolveStatus::Ok);
        assert(capOnly.solveDc() == SolveStatus::Singular);
        assert(std::isfinite(capOnly.nodeVoltage(2)));
    }

    // NonFinite source injection during transient leaves last valid finite output intact and recovers.
    {
        LinearMna rc;
        const auto vin = rc.addVoltageSource(1, 0, 0.0);
        rc.addResistor(1, 2, 1000.0);
        rc.addCapacitor(2, 0, 1e-6);
        assert(rc.prepare(2, 1e-4) == SolveStatus::Ok);
        assert(rc.solveDc() == SolveStatus::Ok);
        assert(rc.setVoltageSourceValue(vin, 5.0));
        for (int i = 0; i < 5; ++i)
            assert(rc.stepTransient() == SolveStatus::Ok);

        const double lastValidV2 = rc.nodeVoltage(2);
        assert(lastValidV2 > 0.5 && std::isfinite(lastValidV2));

        assert(rc.setVoltageSourceValue(vin, std::numeric_limits<double>::quiet_NaN()));
        assert(rc.stepTransient() == SolveStatus::NonFinite);
        assert(exactEqual(rc.nodeVoltage(2), lastValidV2));

        assert(rc.setVoltageSourceValue(vin, std::numeric_limits<double>::infinity()));
        assert(rc.stepTransient() == SolveStatus::NonFinite);
        assert(exactEqual(rc.nodeVoltage(2), lastValidV2));

        assert(rc.setVoltageSourceValue(vin, 5.0));
        assert(rc.stepTransient(0.0) == SolveStatus::InvalidTopology);
        assert(exactEqual(rc.nodeVoltage(2), lastValidV2));
        assert(rc.stepTransient(std::numeric_limits<double>::quiet_NaN()) == SolveStatus::NonFinite);
        assert(exactEqual(rc.nodeVoltage(2), lastValidV2));

        assert(rc.stepTransient() == SolveStatus::Ok);
        assert(rc.nodeVoltage(2) > lastValidV2);
    }
}

void testZeroAllocationsAndNonlinearStampHook()
{
    static_assert(noexcept(std::declval<LinearMna&>().solveDc()));
    static_assert(noexcept(std::declval<LinearMna&>().stepTransient()));
    static_assert(noexcept(std::declval<LinearMna&>().stepTransient(1e-4)));
    static_assert(noexcept(std::declval<LinearMna&>().setVoltageSourceValue(0, 1.0)));
    static_assert(noexcept(std::declval<LinearMna&>().setCurrentSourceValue(0, 1.0)));

    LinearMna rc;
    const auto vin = rc.addVoltageSource(1, 0, 1.0);
    rc.addResistor(1, 2, 1000.0);
    rc.addCapacitor(2, 0, 1e-6);
    assert(rc.prepare(2, 1e-5) == SolveStatus::Ok);

#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    assert(rc.solveDc() == SolveStatus::Ok);
    for (int i = 0; i < 1000; ++i) {
        assert(rc.setVoltageSourceValue(vin, std::sin(0.01 * i)));
        assert(rc.stepTransient() == SolveStatus::Ok);
    }
#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif

    // Verify Wave 2 Newton compatibility: linear MNA (V1=10V, R1=2kOhm) + NonlinearStamp (R2=3kOhm at node 2).
    LinearMna base;
    base.addVoltageSource(1, 0, 10.0);
    base.addResistor(1, 2, 2000.0);
    assert(base.prepare(2, 1e-4) == SolveStatus::Ok);

    const std::size_t dim = base.dimension();
    const std::size_t node2Idx = base.unknownIndexForNode(2);
    assert(dim == 3 && node2Idx == 1);

    struct StampCtx {
        std::size_t dim;
        std::size_t nodeIdx;
        double g;
    } ctx{dim, node2Idx, 1.0 / 3000.0};

    NonlinearStamp nlResistor{
        &ctx,
        [](void* raw, std::span<const double> x, std::span<double> f, std::span<double> j) noexcept -> bool {
            const auto* c = static_cast<const StampCtx*>(raw);
            if (x.size() != c->dim || f.size() != c->dim || j.size() != c->dim * c->dim)
                return false;
            f[c->nodeIdx] += c->g * x[c->nodeIdx];
            j[c->nodeIdx * c->dim + c->nodeIdx] += c->g;
            return true;
        }};

    std::vector<double> linA(dim * dim, 0.0);
    std::vector<double> linB(dim, 0.0);
    assert(base.assembleLinearSystem(linA, linB, false, 1e-4) == SolveStatus::Ok);

    std::vector<double> x(dim, 0.0);
    std::vector<double> residual(dim, 0.0);
    std::vector<double> jacobian(dim * dim, 0.0);
    std::vector<double> delta(dim, 0.0);
    std::vector<std::size_t> pivots(dim, 0);
    std::vector<double> rowScale(dim, 0.0);

    // One Newton step J * delta = -F(x) where F(x) = A*x - b + F_nl(x).
    jacobian = linA;
    for (std::size_t r = 0; r < dim; ++r) {
        double ax = 0.0;
        for (std::size_t c = 0; c < dim; ++c)
            ax += linA[r * dim + c] * x[c];
        residual[r] = ax - linB[r];
    }
    assert(nlResistor.evaluate(nlResistor.context, x, residual, jacobian));
    for (double& val : residual)
        val = -val;
    assert(LinearMna::solveDenseSystem(jacobian, residual, delta, pivots, rowScale) == SolveStatus::Ok);
    for (std::size_t i = 0; i < dim; ++i)
        x[i] += delta[i];

    assert(approxEqual(x[0], 10.0, 1e-12));
    assert(approxEqual(x[1], 6.0, 1e-12));
    assert(approxEqual(x[2], -0.002, 1e-12));
}

struct SmoothPowerDiode {
    std::size_t anodeIdx = LinearMna::kInvalidIndex;
    std::size_t cathodeIdx = LinearMna::kInvalidIndex;
    std::size_t dim = 0;
    double k = 2e-3;
    double eps = 1e-4;
    double gmin = 1e-12;
    bool forceFail = false;
    bool injectNanResidual = false;
    bool injectInfJacobian = false;

    std::pair<double, double> evalIV(double v) const noexcept
    {
        const double r = std::sqrt(v * v + eps * eps);
        const double vp = 0.5 * (v + r);
        const double dvpDv = vp / r;
        const double sqrtVp = std::sqrt(vp);
        const double i = k * vp * sqrtVp + gmin * v;
        const double dIdV = 1.5 * k * sqrtVp * dvpDv + gmin;
        return {i, dIdV};
    }

    static bool stamp(void* raw,
                      std::span<const double> x,
                      std::span<double> f,
                      std::span<double> j) noexcept
    {
        const auto* self = static_cast<const SmoothPowerDiode*>(raw);
        if (self->forceFail)
            return false;
        if (x.size() != self->dim || f.size() != self->dim || j.size() != self->dim * self->dim)
            return false;
        if (self->injectNanResidual) {
            f[0] = std::numeric_limits<double>::quiet_NaN();
            return true;
        }
        if (self->injectInfJacobian) {
            j[0] = std::numeric_limits<double>::infinity();
            return true;
        }

        const double va = (self->anodeIdx != LinearMna::kInvalidIndex) ? x[self->anodeIdx] : 0.0;
        const double vk = (self->cathodeIdx != LinearMna::kInvalidIndex) ? x[self->cathodeIdx] : 0.0;
        const auto [i, g] = self->evalIV(va - vk);
        if (self->anodeIdx != LinearMna::kInvalidIndex) {
            f[self->anodeIdx] += i;
            j[self->anodeIdx * self->dim + self->anodeIdx] += g;
        }
        if (self->cathodeIdx != LinearMna::kInvalidIndex) {
            f[self->cathodeIdx] -= i;
            j[self->cathodeIdx * self->dim + self->cathodeIdx] += g;
        }
        if (self->anodeIdx != LinearMna::kInvalidIndex && self->cathodeIdx != LinearMna::kInvalidIndex) {
            j[self->anodeIdx * self->dim + self->cathodeIdx] -= g;
            j[self->cathodeIdx * self->dim + self->anodeIdx] -= g;
        }
        return true;
    }
};

struct SmoothTriodeLike {
    std::size_t plateIdx = LinearMna::kInvalidIndex;
    std::size_t gridIdx = LinearMna::kInvalidIndex;
    std::size_t cathodeIdx = LinearMna::kInvalidIndex;
    std::size_t dim = 0;
    double mu = 100.0;
    double k = 2e-3;
    double eps2 = 1e-8;
    double gmin = 1e-12;

    std::pair<double, std::pair<double, double>> evalIp(double vpk, double vgk) const noexcept
    {
        const double veff = vpk / mu + vgk;
        const double r = std::sqrt(veff * veff + eps2);
        const double e1 = 0.5 * (veff + r);
        const double de1Dveff = e1 / r;
        const double sqrtE1 = std::sqrt(e1);
        const double ip = k * e1 * sqrtE1 + gmin * vpk;
        const double dIpDe1 = 1.5 * k * sqrtE1 * de1Dveff;
        return {ip, {dIpDe1 / mu + gmin, dIpDe1}};
    }

    static bool stamp(void* raw,
                      std::span<const double> x,
                      std::span<double> f,
                      std::span<double> j) noexcept
    {
        const auto* self = static_cast<const SmoothTriodeLike*>(raw);
        if (x.size() != self->dim || f.size() != self->dim || j.size() != self->dim * self->dim)
            return false;
        const double vp = x[self->plateIdx];
        const double vg = x[self->gridIdx];
        const double vk = x[self->cathodeIdx];
        const auto [ip, deriv] = self->evalIp(vp - vk, vg - vk);
        const double dVpk = deriv.first;
        const double dVgk = deriv.second;
        const double dVk = -(dVpk + dVgk);

        f[self->plateIdx] += ip;
        f[self->cathodeIdx] -= ip;

        j[self->plateIdx * self->dim + self->plateIdx] += dVpk;
        j[self->plateIdx * self->dim + self->gridIdx] += dVgk;
        j[self->plateIdx * self->dim + self->cathodeIdx] += dVk;

        j[self->cathodeIdx * self->dim + self->plateIdx] -= dVpk;
        j[self->cathodeIdx * self->dim + self->gridIdx] -= dVgk;
        j[self->cathodeIdx * self->dim + self->cathodeIdx] -= dVk;
        return true;
    }
};

void testNonlinearDcAndTransientConvergence()
{
    // 1. Nonlinear diode DC & transient RC clipper verification.
    {
        constexpr double r1 = 1000.0;
        constexpr double c1 = 1e-8;
        constexpr double dt = 5e-6;

        LinearMna mna;
        const auto vin = mna.addVoltageSource(1, 0, 5.0);
        mna.addResistor(1, 2, r1);
        mna.addCapacitor(2, 0, c1);

        SmoothPowerDiode diode{};
        mna.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
        assert(!mna.isPrepared());
        assert(mna.prepare(2, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        diode.anodeIdx = mna.unknownIndexForNode(2);
        diode.cathodeIdx = LinearMna::kInvalidIndex;
        diode.dim = mna.dimension();

        assert(mna.solveDc() == SolveStatus::Ok);
        assert(mna.lastIterationCount() >= 2 && mna.lastIterationCount() <= 20);
        const double v2Dc = mna.nodeVoltage(2);
        const double iDiodeDc = diode.evalIV(v2Dc).first;
        assert(approxEqual(mna.nodeVoltage(1), 5.0, 1e-12));
        assert(approxEqual((5.0 - v2Dc) / r1 - iDiodeDc, 0.0, 1e-10));
        assert(approxEqual(mna.voltageSourceCurrent(vin), -(5.0 - v2Dc) / r1, 1e-10));

        // Already-converged DC solve converges in 1 Newton iteration.
        assert(mna.solveDc() == SolveStatus::Ok);
        assert(mna.lastIterationCount() == 1);

        // Sine transient from zero DC: verify discrete KCL at every step & asymmetric clipping.
        assert(mna.setVoltageSourceValue(vin, 0.0));
        assert(mna.solveDc() == SolveStatus::Ok);
        double minV2 = 0.0;
        double maxV2 = 0.0;
        const double omega = 2.0 * std::numbers::pi * 1000.0;
        const double gEq = (2.0 * c1) / dt;
        for (int n = 1; n <= 200; ++n) {
            const double iHist = gEq * mna.capacitorVoltage(0) + mna.capacitorCurrent(0);
            const double vs = 5.0 * std::sin(omega * n * dt);
            assert(mna.setVoltageSourceValue(vin, vs));
            assert(mna.stepTransient() == SolveStatus::Ok);
            const double v2 = mna.nodeVoltage(2);
            const double iNl = diode.evalIV(v2).first;
            const double discreteKcl = (v2 - vs) / r1 + iNl + (gEq * v2 - iHist);
            assert(std::abs(discreteKcl) < 1e-10);
            minV2 = std::min(minV2, v2);
            maxV2 = std::max(maxV2, v2);
        }
        assert(std::abs(minV2) > maxV2 + 0.5);
    }

    // 2. Three-terminal triode-like stage (plate/grid/cathode off-diagonal Jacobian coupling).
    {
        constexpr double bPlus = 150.0; // <= 50 * 5 V, converges with default NewtonConfig.
        constexpr double rp = 100e3;
        constexpr double rg = 10e3;
        constexpr double rk = 2700.0;
        constexpr double ck = 0.68e-6;
        constexpr double dt = 1.0 / 48000.0;

        LinearMna mna;
        mna.addVoltageSource(1, 0, bPlus);
        const auto vGridSrc = mna.addVoltageSource(5, 0, -0.5);
        mna.addResistor(1, 2, rp); // Plate load
        mna.addResistor(5, 3, rg); // Grid stopper
        mna.addResistor(4, 0, rk); // Cathode bias resistor
        mna.addCapacitor(4, 0, ck);

        SmoothTriodeLike triode{};
        mna.addNonlinearStamp(NonlinearStamp{&triode, SmoothTriodeLike::stamp});
        assert(mna.prepare(5, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        triode.plateIdx = mna.unknownIndexForNode(2);
        triode.gridIdx = mna.unknownIndexForNode(3);
        triode.cathodeIdx = mna.unknownIndexForNode(4);
        triode.dim = mna.dimension();

        assert(mna.solveDc() == SolveStatus::Ok);
        const double vp = mna.nodeVoltage(2);
        const double vg = mna.nodeVoltage(3);
        const double vk = mna.nodeVoltage(4);
        const double ip = triode.evalIp(vp - vk, vg - vk).first;
        assert(vp > 50.0 && vp < bPlus);
        assert(vk > 0.1 && vk < 5.0);
        assert(approxEqual((bPlus - vp) / rp - ip, 0.0, 1e-10));
        assert(approxEqual(vk / rk - ip, 0.0, 1e-10));

        double vpMin = vp;
        double vpMax = vp;
        for (int n = 1; n <= 96; ++n) {
            const double vgIn = -0.5 + 1.0 * std::sin(2.0 * std::numbers::pi * 1000.0 * n * dt);
            assert(mna.setVoltageSourceValue(vGridSrc, vgIn));
            assert(mna.stepTransient() == SolveStatus::Ok);
            vpMin = std::min(vpMin, mna.nodeVoltage(2));
            vpMax = std::max(vpMax, mna.nodeVoltage(2));
        }
        assert(vpMax - vpMin > 10.0);
    }
}

void testStepLimitingFromFarInitialGuess()
{
    LinearMna mna;
    const auto vin = mna.addVoltageSource(1, 0, 25.0);
    mna.addResistor(1, 2, 1000.0);
    SmoothPowerDiode diode{};
    mna.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
    assert(mna.prepare(2, 1e-4) == SolveStatus::Ok);
    diode.anodeIdx = mna.unknownIndexForNode(2);
    diode.cathodeIdx = LinearMna::kInvalidIndex;
    diode.dim = mna.dimension();

    // From 0 V, nonlinear port node 2 settles near 4.68 V; maxVoltageStep = 0.25 V requires >= 18 steps.
    mna.setNewtonConfig(NewtonConfig{10, 1e-9, 1e-7, 0.25});
    assert(mna.solveDc() == SolveStatus::ConvergenceFailed);
    assert(mna.lastIterationCount() == 10);
    assert(exactEqual(mna.nodeVoltage(1), 0.0) && exactEqual(mna.nodeVoltage(2), 0.0));

    mna.setNewtonConfig(NewtonConfig{50, 1e-9, 1e-7, 0.25});
    assert(mna.solveDc() == SolveStatus::Ok);
    assert(mna.lastIterationCount() >= 18);
    assert(approxEqual(mna.nodeVoltage(1), 25.0, 1e-10));
    assert(approxEqual((25.0 - mna.nodeVoltage(2)) / 1000.0 - diode.evalIV(mna.nodeVoltage(2)).first, 0.0, 1e-10));

    // Far high initial guess: jump to 100 V (v2 ~ 12.2 V), then step down to 1 V (v2 ~ 0.6 V) with maxVoltageStep = 0.5 V.
    mna.setNewtonConfig(NewtonConfig{60, 1e-9, 1e-7, 0.5});
    assert(mna.setVoltageSourceValue(vin, 100.0));
    assert(mna.solveDc() == SolveStatus::Ok);
    assert(approxEqual(mna.nodeVoltage(1), 100.0, 1e-10));

    assert(mna.setVoltageSourceValue(vin, 1.0));
    assert(mna.solveDc() == SolveStatus::Ok);
    assert(mna.lastIterationCount() >= 20);
    assert(approxEqual(mna.nodeVoltage(1), 1.0, 1e-10));
    assert(approxEqual((1.0 - mna.nodeVoltage(2)) / 1000.0 - diode.evalIV(mna.nodeVoltage(2)).first, 0.0, 1e-10));
}

void testSetResistorValueAndConfigValidation()
{
    LinearMna div;
    div.addVoltageSource(1, 0, 10.0);
    div.addResistor(1, 2, 2000.0);
    const auto r2Idx = div.addResistor(2, 0, 3000.0);

    // Must fail before prepare().
    assert(!div.setResistorValue(r2Idx, 6000.0));

    assert(div.prepare(2, 1e-4) == SolveStatus::Ok);
    assert(div.solveDc() == SolveStatus::Ok);
    assert(div.lastIterationCount() == 1);
    assert(approxEqual(div.nodeVoltage(2), 6.0, 1e-12));

    // Reject out-of-bounds, non-positive, and non-finite resistance values.
    assert(!div.setResistorValue(99, 1000.0));
    assert(!div.setResistorValue(r2Idx, 0.0));
    assert(!div.setResistorValue(r2Idx, -100.0));
    assert(!div.setResistorValue(r2Idx, std::numeric_limits<double>::quiet_NaN()));
    assert(!div.setResistorValue(r2Idx, std::numeric_limits<double>::infinity()));
    assert(div.solveDc() == SolveStatus::Ok);
    assert(approxEqual(div.nodeVoltage(2), 6.0, 1e-12));

    // Valid dynamic update preserves prepared state and updates solution immediately.
    assert(div.setResistorValue(r2Idx, 6000.0));
    assert(div.isPrepared());
    assert(div.solveDc() == SolveStatus::Ok);
    assert(approxEqual(div.nodeVoltage(2), 7.5, 1e-12));

    // Config defaults and invalid NewtonConfig rejection.
    const NewtonConfig defaults = div.newtonConfig();
    assert(defaults.maxIterations == 50);
    assert(exactEqual(defaults.residualAbsTol, 1e-9));
    assert(exactEqual(defaults.updateAbsTol, 1e-7));
    assert(exactEqual(defaults.maxVoltageStep, 5.0));

    SmoothPowerDiode diode{};
    div.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
    assert(!div.isPrepared());
    assert(!div.setResistorValue(r2Idx, 3000.0));

    assert(div.prepare(2, 1e-4) == SolveStatus::Ok);
    diode.anodeIdx = div.unknownIndexForNode(2);
    diode.cathodeIdx = LinearMna::kInvalidIndex;
    diode.dim = div.dimension();
    assert(div.solveDc() == SolveStatus::Ok);
    const double savedV2 = div.nodeVoltage(2);

    div.setNewtonConfig(NewtonConfig{0, 1e-9, 1e-7, 5.0});
    assert(div.newtonConfig().maxIterations == 0);
    assert(div.solveDc() == SolveStatus::ConvergenceFailed);
    assert(exactEqual(div.nodeVoltage(2), savedV2));

    div.setNewtonConfig(NewtonConfig{50, 1e-9, 1e-7, 0.0});
    assert(div.solveDc() == SolveStatus::InvalidTopology);
    assert(exactEqual(div.nodeVoltage(2), savedV2));

    div.setNewtonConfig(NewtonConfig{50, std::numeric_limits<double>::quiet_NaN(), 1e-7, 5.0});
    assert(div.solveDc() == SolveStatus::NonFinite);
    assert(exactEqual(div.nodeVoltage(2), savedV2));
}

void testConvergenceFailedAndCallbackRollback()
{
    // Null NonlinearStamp callback rejected at prepare().
    {
        LinearMna bad;
        bad.addVoltageSource(1, 0, 1.0);
        bad.addNonlinearStamp(NonlinearStamp{nullptr, nullptr});
        assert(bad.prepare(1, 1e-4) == SolveStatus::InvalidTopology);
        assert(!bad.isPrepared());
    }

    LinearMna mna;
    const auto vin = mna.addVoltageSource(1, 0, 5.0);
    mna.addResistor(1, 2, 1000.0);
    mna.addCapacitor(2, 0, 1e-6);
    SmoothPowerDiode diode{};
    mna.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
    assert(mna.prepare(2, 1e-5) == SolveStatus::Ok);
    diode.anodeIdx = mna.unknownIndexForNode(2);
    diode.cathodeIdx = LinearMna::kInvalidIndex;
    diode.dim = mna.dimension();

    assert(mna.setVoltageSourceValue(vin, 0.0));
    assert(mna.solveDc() == SolveStatus::Ok);
    assert(mna.setVoltageSourceValue(vin, 5.0));
    for (int i = 0; i < 10; ++i)
        assert(mna.stepTransient() == SolveStatus::Ok);

    const std::vector<double> savedUnknowns(mna.unknowns().begin(), mna.unknowns().end());
    const double savedCapV = mna.capacitorVoltage(0);
    const double savedCapI = mna.capacitorCurrent(0);
    assert(savedCapV > 0.01 && savedCapI > 0.0);

    auto assertStateUnchanged = [&]() {
        const auto cur = mna.unknowns();
        assert(cur.size() == savedUnknowns.size());
        for (std::size_t i = 0; i < cur.size(); ++i)
            assert(exactEqual(cur[i], savedUnknowns[i]));
        assert(exactEqual(mna.capacitorVoltage(0), savedCapV));
        assert(exactEqual(mna.capacitorCurrent(0), savedCapI));
    };

    // 1. ConvergenceFailed rollback on both stepTransient and solveDc.
    mna.setNewtonConfig(NewtonConfig{1, 1e-9, 1e-7, 5.0});
    assert(mna.setVoltageSourceValue(vin, 50.0));
    assert(mna.stepTransient() == SolveStatus::ConvergenceFailed);
    assert(mna.lastIterationCount() == 1);
    assertStateUnchanged();
    assert(mna.solveDc() == SolveStatus::ConvergenceFailed);
    assert(mna.lastIterationCount() == 1);
    assertStateUnchanged();

    // 2. Callback returning false -> NonFinite without mutating solution_ or capStates_.
    mna.setNewtonConfig(NewtonConfig{});
    assert(mna.setVoltageSourceValue(vin, 5.0));
    diode.forceFail = true;
    assert(mna.stepTransient() == SolveStatus::NonFinite);
    assertStateUnchanged();
    assert(mna.solveDc() == SolveStatus::NonFinite);
    assertStateUnchanged();
    diode.forceFail = false;

    // 3. Callback injecting NaN in residual or Inf in Jacobian -> NonFinite without mutation.
    diode.injectNanResidual = true;
    assert(mna.stepTransient() == SolveStatus::NonFinite);
    assertStateUnchanged();
    diode.injectNanResidual = false;

    diode.injectInfJacobian = true;
    assert(mna.stepTransient() == SolveStatus::NonFinite);
    assertStateUnchanged();
    diode.injectInfJacobian = false;

    // 4. Recovery after failures.
    assert(mna.stepTransient() == SolveStatus::Ok);
    assert(mna.capacitorVoltage(0) > savedCapV);

    // 5. resetTopology() clears nonlinearStamps_ and resets lastIterationCount().
    mna.resetTopology();
    assert(mna.lastIterationCount() == 0);
    mna.addVoltageSource(1, 0, 5.0);
    mna.addResistor(1, 0, 1000.0);
    assert(mna.prepare(1, 1e-5) == SolveStatus::Ok);
    assert(mna.solveDc() == SolveStatus::Ok);
    assert(mna.lastIterationCount() == 1);
}

void testZeroAllocationsWithActiveNonlinearStamps()
{
    static_assert(noexcept(std::declval<LinearMna&>().setNewtonConfig(NewtonConfig{})));
    static_assert(noexcept(std::declval<const LinearMna&>().newtonConfig()));
    static_assert(noexcept(std::declval<const LinearMna&>().lastIterationCount()));
    static_assert(noexcept(std::declval<LinearMna&>().setResistorValue(0, 1000.0)));

    LinearMna nl;
    const auto vin = nl.addVoltageSource(1, 0, 1.0);
    const auto r1Idx = nl.addResistor(1, 2, 1000.0);
    nl.addCapacitor(2, 0, 1e-6);
    SmoothPowerDiode diode{};
    nl.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
    assert(nl.prepare(2, 1e-5) == SolveStatus::Ok);
    diode.anodeIdx = nl.unknownIndexForNode(2);
    diode.cathodeIdx = LinearMna::kInvalidIndex;
    diode.dim = nl.dimension();

#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    assert(nl.solveDc() == SolveStatus::Ok);
    for (int i = 0; i < 1000; ++i) {
        assert(nl.setResistorValue(r1Idx, 1000.0 + 10.0 * (i % 5)));
        assert(nl.setVoltageSourceValue(vin, 2.0 * std::sin(0.02 * i)));
        assert(nl.stepTransient() == SolveStatus::Ok);
    }
#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
}

void testDcInductorShortAndNonlinearCompat()
{
    // DC inductor short and branch current conservation:
    // V1 = 12 V (1->0), R1 = 100 (1->2), L1 = 2 H (2->3), R2 = 200 (3->4), L2 = 0.5 H (4->0).
    LinearMna mna;
    const auto v1 = mna.addVoltageSource(1, 0, 12.0);
    mna.addResistor(1, 2, 100.0);
    const auto l1 = mna.addInductor(2, 3, 2.0);
    mna.addResistor(3, 4, 200.0);
    const auto l2 = mna.addInductor(4, 0, 0.5);

    assert(mna.inductorCount() == 2);
    assert(mna.prepare(4, 1e-4) == SolveStatus::Ok);
    assert(mna.dimension() == 4 + 1 + 2);
    assert(mna.unknownIndexForVoltageSource(v1) == 4);
    assert(mna.unknownIndexForInductor(l1) == 5);
    assert(mna.unknownIndexForInductor(l2) == 6);
    assert(mna.unknownIndexForInductor(2) == LinearMna::kInvalidIndex);

    assert(mna.solveDc() == SolveStatus::Ok);
    assert(approxEqual(mna.nodeVoltage(1), 12.0, 1e-12));
    assert(approxEqual(mna.nodeVoltage(2), 8.0, 1e-12));
    assert(approxEqual(mna.nodeVoltage(3), 8.0, 1e-12));
    assert(approxEqual(mna.nodeVoltage(4), 0.0, 1e-12));
    assert(approxEqual(mna.inductorVoltage(l1), 0.0, 1e-12));
    assert(approxEqual(mna.inductorVoltage(l2), 0.0, 1e-12));
    assert(approxEqual(mna.inductorCurrent(l1), 0.04, 1e-12));
    assert(approxEqual(mna.inductorCurrent(l2), 0.04, 1e-12));
    assert(approxEqual(mna.voltageSourceCurrent(v1), -0.04, 1e-12));

    // DC steady-state preservation on subsequent stepTransient().
    assert(mna.stepTransient() == SolveStatus::Ok);
    assert(approxEqual(mna.inductorCurrent(l1), 0.04, 1e-12));
    assert(approxEqual(mna.inductorCurrent(l2), 0.04, 1e-12));

    // Parameter validation for inductors and VCCS.
    {
        LinearMna bad;
        bad.addInductor(1, 0, 0.0);
        assert(bad.prepare(1, 1e-4) == SolveStatus::InvalidTopology);

        bad.resetTopology();
        bad.addInductor(1, 0, std::numeric_limits<double>::quiet_NaN());
        assert(bad.prepare(1, 1e-4) == SolveStatus::NonFinite);

        bad.resetTopology();
        bad.addInductor(1, 3, 1.0);
        assert(bad.prepare(2, 1e-4) == SolveStatus::InvalidTopology);

        bad.resetTopology();
        bad.addVccs(1, 0, 2, 0, std::numeric_limits<double>::infinity());
        assert(bad.prepare(2, 1e-4) == SolveStatus::NonFinite);

        bad.resetTopology();
        bad.addVccs(1, 0, 3, 0, 1e-3);
        assert(bad.prepare(2, 1e-4) == SolveStatus::InvalidTopology);

        // Inductor directly in parallel with ideal voltage source -> Singular at DC.
        bad.resetTopology();
        bad.addVoltageSource(1, 0, 5.0);
        bad.addInductor(1, 0, 1.0);
        assert(bad.prepare(1, 1e-4) == SolveStatus::Ok);
        assert(bad.solveDc() == SolveStatus::Singular);
    }

    // Nonlinear Newton compatibility with inductor branch unknown.
    {
        LinearMna nl;
        nl.addVoltageSource(1, 0, 10.0);
        nl.addResistor(1, 2, 1000.0);
        const auto ind = nl.addInductor(2, 3, 0.1);
        SmoothPowerDiode diode{};
        nl.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
        assert(nl.prepare(3, 1e-4) == SolveStatus::Ok);
        diode.anodeIdx = nl.unknownIndexForNode(3);
        diode.cathodeIdx = LinearMna::kInvalidIndex;
        diode.dim = nl.dimension();

        assert(nl.solveDc() == SolveStatus::Ok);
        const double v3 = nl.nodeVoltage(3);
        const double iD = diode.evalIV(v3).first;
        assert(approxEqual(nl.nodeVoltage(2), v3, 1e-12));
        assert(approxEqual(nl.inductorCurrent(ind), iD, 1e-11));
        assert(approxEqual((10.0 - v3) / 1000.0 - iD, 0.0, 1e-10));

        assert(nl.stepTransient() == SolveStatus::Ok);
        assert(approxEqual(nl.inductorCurrent(ind), iD, 1e-11));
    }
}

void testRlTransientStepAndResetState()
{
    constexpr double vStep = 10.0;
    constexpr double r = 100.0;
    constexpr double l = 0.05; // tau = L/R = 500 us
    constexpr double tau = l / r;
    constexpr double dt = 5e-7;
    constexpr int steps = 4000; // 2 ms = 4 * tau

    for (IntegrationMethod method : {IntegrationMethod::BackwardEuler, IntegrationMethod::Trapezoidal}) {
        LinearMna rl;
        const auto vin = rl.addVoltageSource(1, 0, 0.0);
        rl.addResistor(1, 2, r);
        const auto ind = rl.addInductor(2, 0, l);
        assert(rl.prepare(2, dt, method) == SolveStatus::Ok);
        assert(rl.solveDc() == SolveStatus::Ok);
        assert(exactEqual(rl.inductorCurrent(ind), 0.0));

        assert(rl.setVoltageSourceValue(vin, vStep));
        double maxErrI = 0.0;
        double maxErrV = 0.0;
        double firstStepI = 0.0;
        for (int n = 1; n <= steps; ++n) {
            assert(rl.stepTransient() == SolveStatus::Ok);
            const double t = n * dt;
            const double exactI = (vStep / r) * (1.0 - std::exp(-t / tau));
            const double exactV = vStep * std::exp(-t / tau);
            maxErrI = std::max(maxErrI, std::abs(rl.inductorCurrent(ind) - exactI));
            maxErrV = std::max(maxErrV, std::abs(rl.inductorVoltage(ind) - exactV));
            if (n == 1)
                firstStepI = rl.inductorCurrent(ind);
        }
        assert(maxErrI < 1e-4);
        assert(maxErrV < 1e-2);

        // resetState() zeroes history and reproduces exact initial transient trajectory.
        rl.resetState();
        assert(exactEqual(rl.inductorCurrent(ind), 0.0));
        assert(exactEqual(rl.inductorVoltage(ind), 0.0));
        assert(exactEqual(rl.nodeVoltage(2), 0.0));
        assert(rl.stepTransient() == SolveStatus::Ok);
        assert(approxEqual(rl.inductorCurrent(ind), firstStepI, 1e-15));
    }
}

void testVccsAndTransformerReflection()
{
    static_assert(noexcept(std::declval<LinearMna&>().setVccsTransconductance(0, 1.0)));
    static_assert(noexcept(std::declval<const LinearMna&>().inductorCount()));
    static_assert(noexcept(std::declval<const LinearMna&>().unknownIndexForInductor(0)));
    static_assert(noexcept(std::declval<const LinearMna&>().inductorCurrent(0)));
    static_assert(noexcept(std::declval<const LinearMna&>().inductorVoltage(0)));

    // 1. Ideal/lossy VCCS transformer reflection check + dynamic setVccsTransconductance().
    // Primary node 2 (driven by V_in = 10 V through R_src = 100 Ohm) coupled to secondary node 3 (load Z_L = 8 Ohm).
    // Secondary Norton source: V_sec_ideal = -V_p / N with series R_sec = 0.001 Ohm -> I_N = -V_p / (N * R_sec).
    // Reflected primary current: I_p = V_p / (N^2 * R_sec) + V_s / (N * R_sec) = V_p / (N^2 * (R_sec + Z_L)).
    {
        constexpr double vIn = 10.0;
        constexpr double rSrc = 100.0;
        constexpr double rSec = 0.001;
        constexpr double zLoad = 8.0;
        double turnsRatio = 10.0;

        LinearMna xf;
        const auto vSrc = xf.addVoltageSource(1, 0, vIn);
        xf.addResistor(1, 2, rSrc);
        const auto gSelf = xf.addVccs(2, 0, 2, 0, 1.0 / (turnsRatio * turnsRatio * rSec));
        const auto gFb = xf.addVccs(2, 0, 3, 0, 1.0 / (turnsRatio * rSec));
        const auto gSec = xf.addVccs(3, 0, 2, 0, 1.0 / (turnsRatio * rSec));
        xf.addResistor(3, 0, rSec);
        xf.addResistor(3, 0, zLoad);

        // Must reject setVccsTransconductance before prepare().
        assert(!xf.setVccsTransconductance(gSelf, 1.0));
        assert(xf.prepare(3, 1e-4) == SolveStatus::Ok);
        assert(!xf.setVccsTransconductance(99, 1.0));
        assert(!xf.setVccsTransconductance(gSelf, std::numeric_limits<double>::quiet_NaN()));
        assert(!xf.setVccsTransconductance(gSelf, std::numeric_limits<double>::infinity()));

        auto verifyTurnsRatio = [&](double n) {
            assert(xf.solveDc() == SolveStatus::Ok);
            const double vp = xf.nodeVoltage(2);
            const double vs = xf.nodeVoltage(3);
            const double ip = -xf.voltageSourceCurrent(vSrc);
            const double iLoad = vs / zLoad;
            const double expectedZp = n * n * (rSec + zLoad);
            const double expectedRatio = -(1.0 / n) * (zLoad / (rSec + zLoad));
            assert(approxEqual(vs / vp, expectedRatio, 1e-9));
            assert(approxEqual(vp / ip, expectedZp, 1e-7));
            assert(approxEqual(iLoad / ip, -n, 1e-9));
        };

        verifyTurnsRatio(turnsRatio);

        // Dynamically switch turns ratio N = 10 -> N = 20 without re-preparing (zero allocs).
        turnsRatio = 20.0;
        assert(xf.setVccsTransconductance(gSelf, 1.0 / (turnsRatio * turnsRatio * rSec)));
        assert(xf.setVccsTransconductance(gFb, 1.0 / (turnsRatio * rSec)));
        assert(xf.setVccsTransconductance(gSec, 1.0 / (turnsRatio * rSec)));
        assert(xf.isPrepared());
        verifyTurnsRatio(turnsRatio);
    }

    // 2. Transformer with magnetizing primary inductor L_m = 15 H (OT model check) + zero-alloc loop.
    {
        constexpr double turnsRatio = 22.3606798; // sqrt(4000 / 8)
        constexpr double rSec = 0.4;
        constexpr double zLoad = 8.0;
        constexpr double rSrc = 1000.0;
        constexpr double lMag = 15.0;
        constexpr double dt = 1.0 / 96000.0;
        constexpr double freq = 1000.0;
        const double omega = 2.0 * std::numbers::pi * freq;

        LinearMna ot;
        const auto vSrc = ot.addVoltageSource(1, 0, 0.0);
        ot.addResistor(1, 2, rSrc);
        const auto ind = ot.addInductor(2, 0, lMag);
        const auto gSelf = ot.addVccs(2, 0, 2, 0, 1.0 / (turnsRatio * turnsRatio * rSec));
        const auto gFb = ot.addVccs(2, 0, 3, 0, 1.0 / (turnsRatio * rSec));
        const auto gSec = ot.addVccs(3, 0, 2, 0, 1.0 / (turnsRatio * rSec));
        ot.addResistor(3, 0, rSec);
        ot.addResistor(3, 0, zLoad);
        assert(ot.prepare(3, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(ot.solveDc() == SolveStatus::Ok);
        assert(approxEqual(ot.nodeVoltage(2), 0.0, 1e-12));
        assert(approxEqual(ot.inductorCurrent(ind), 0.0, 1e-12));

#if TWEAKER40_HAS_MALLINFO2
        const auto before = mallinfo2();
#endif
        double maxVp = 0.0;
        double maxVs = 0.0;
        for (int n = 1; n <= 480; ++n) {
            assert(ot.setVccsTransconductance(gSelf, 1.0 / (turnsRatio * turnsRatio * rSec)));
            assert(ot.setVccsTransconductance(gFb, 1.0 / (turnsRatio * rSec)));
            assert(ot.setVccsTransconductance(gSec, 1.0 / (turnsRatio * rSec)));
            assert(ot.setVoltageSourceValue(vSrc, 10.0 * std::sin(omega * n * dt)));
            assert(ot.stepTransient() == SolveStatus::Ok);
            if (n > 240) {
                maxVp = std::max(maxVp, std::abs(ot.nodeVoltage(2)));
                maxVs = std::max(maxVs, std::abs(ot.nodeVoltage(3)));
            }
        }
#if TWEAKER40_HAS_MALLINFO2
        const auto after = mallinfo2();
        assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
        const double expectedRatio = (1.0 / turnsRatio) * (zLoad / (rSec + zLoad));
        assert(approxEqual(maxVs / maxVp, expectedRatio, 1e-3));
    }
}

void testWoodburyOptimizationAndParity()
{
    static_assert(noexcept(std::declval<const LinearMna&>().isWoodburyActive()));
    static_assert(noexcept(std::declval<const LinearMna&>().nonlinearPortCount()));

    // 1. Numeric parity (<= 1e-11) between Woodbury (K=3 < N=10) and full-matrix fallback (K=N)
    //    across DC, steady transient, resistor/VCCS dirty-flag invalidation, and variable sub-step dt.
    for (IntegrationMethod method : {IntegrationMethod::Trapezoidal, IntegrationMethod::BackwardEuler}) {
        constexpr double dt = 1.0 / 48000.0;
        constexpr double bPlus = 150.0;

        auto buildCircuit = [&](LinearMna& mna,
                                SmoothTriodeLike& triode,
                                std::size_t& vInIdx,
                                std::size_t& rPlateIdx,
                                std::size_t& gmIdx,
                                bool forceFullMatrix) {
            mna.addVoltageSource(1, 0, bPlus);
            vInIdx = mna.addVoltageSource(6, 0, 0.0);
            rPlateIdx = mna.addResistor(1, 2, 100e3);
            mna.addResistor(6, 7, 10e3);
            mna.addResistor(7, 3, 22e3);
            mna.addResistor(4, 0, 2700.0);
            mna.addCapacitor(4, 0, 0.68e-6);
            mna.addCapacitor(2, 5, 22e-9);
            mna.addResistor(5, 0, 470e3);
            mna.addResistor(5, 8, 10e3);
            mna.addCapacitor(8, 0, 1e-9);
            gmIdx = mna.addVccs(8, 0, 5, 0, 1e-4);

            constexpr std::size_t kNodes = 8;
            constexpr std::size_t kDim = kNodes + 2;
            triode.plateIdx = 1;   // node 2
            triode.gridIdx = 2;    // node 3
            triode.cathodeIdx = 3; // node 4
            triode.dim = kDim;
            mna.addNonlinearStamp(NonlinearStamp{&triode, SmoothTriodeLike::stamp});

            if (forceFullMatrix) {
                static constexpr double kTinyGmin = 1e-18;
                static std::size_t sDim = kDim;
                sDim = kDim;
                mna.addNonlinearStamp(NonlinearStamp{
                    &sDim,
                    [](void* raw, std::span<const double> x, std::span<double> f, std::span<double> j) noexcept -> bool {
                        const std::size_t dim = *static_cast<const std::size_t*>(raw);
                        if (x.size() != dim || f.size() != dim || j.size() != dim * dim)
                            return false;
                        for (std::size_t i = 0; i < dim; ++i) {
                            f[i] += kTinyGmin * x[i];
                            j[i * dim + i] += kTinyGmin;
                        }
                        return true;
                    }});
            }

            assert(mna.prepare(kNodes, dt, method) == SolveStatus::Ok);
        };

        LinearMna wb;
        LinearMna full;
        SmoothTriodeLike triodeWb{};
        SmoothTriodeLike triodeFull{};
        std::size_t vInWb = 0, rPlateWb = 0, gmWb = 0;
        std::size_t vInFull = 0, rPlateFull = 0, gmFull = 0;
        buildCircuit(wb, triodeWb, vInWb, rPlateWb, gmWb, false);
        buildCircuit(full, triodeFull, vInFull, rPlateFull, gmFull, true);

        assert(wb.nonlinearPortCount() == 3);
        assert(full.nonlinearPortCount() == full.dimension());
        assert(!wb.isWoodburyActive());
        assert(!full.isWoodburyActive());

        assert(wb.solveDc() == SolveStatus::Ok);
        assert(full.solveDc() == SolveStatus::Ok);
        assert(wb.isWoodburyActive());
        assert(!full.isWoodburyActive());

        auto assertParity = [&]() {
            const auto uw = wb.unknowns();
            const auto uf = full.unknowns();
            assert(uw.size() == uf.size());
            for (std::size_t i = 0; i < uw.size(); ++i)
                assert(approxEqual(uw[i], uf[i], 1e-11));
        };
        assertParity();

#if TWEAKER40_HAS_MALLINFO2
        const auto before = mallinfo2();
#endif
        const double omega = 2.0 * std::numbers::pi * 1000.0;
        for (int n = 1; n <= 100; ++n) {
            const double vin = 1.5 * std::sin(omega * n * dt);
            assert(wb.setVoltageSourceValue(vInWb, vin));
            assert(full.setVoltageSourceValue(vInFull, vin));

            // Same resistor & VCCS value must preserve matrix cache; changed value at n==40 must invalidate & rebuild.
            const double rPlate = (n >= 40) ? 82e3 : 100e3;
            const double gm = (n >= 65) ? 2.5e-4 : 1e-4;
            assert(wb.setResistorValue(rPlateWb, rPlate));
            assert(full.setResistorValue(rPlateFull, rPlate));
            assert(wb.setVccsTransconductance(gmWb, gm));
            assert(full.setVccsTransconductance(gmFull, gm));

            if (n == 55 || n == 56) {
                // Variable sub-step dt followed by return to nominal dt.
                const double subDt = dt / 8.0;
                assert(wb.stepTransient(subDt) == SolveStatus::Ok);
                assert(full.stepTransient(subDt) == SolveStatus::Ok);
            } else {
                assert(wb.stepTransient() == SolveStatus::Ok);
                assert(full.stepTransient() == SolveStatus::Ok);
            }
            assert(wb.isWoodburyActive());
            assert(!full.isWoodburyActive());
            assertParity();
        }
#if TWEAKER40_HAS_MALLINFO2
        const auto after = mallinfo2();
        assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
    }

    // 2. Variable sub-step dt accuracy on an RL + nonlinear diode circuit (verifies cached indREq_ updates).
    {
        constexpr double dt = 2e-5;
        LinearMna wb;
        LinearMna full;
        SmoothPowerDiode diodeWb{};
        SmoothPowerDiode diodeFull{};

        auto setupRlDiode = [&](LinearMna& mna, SmoothPowerDiode& d, std::size_t& vInIdx, bool forceFull) {
            vInIdx = mna.addVoltageSource(1, 0, 0.0);
            mna.addResistor(1, 2, 100.0);
            mna.addInductor(2, 3, 0.02);
            mna.addResistor(3, 0, 1000.0);
            d.anodeIdx = 2; // node 3
            d.cathodeIdx = LinearMna::kInvalidIndex;
            d.dim = 5;
            mna.addNonlinearStamp(NonlinearStamp{&d, SmoothPowerDiode::stamp});
            if (forceFull) {
                static std::size_t sDim = 5;
                mna.addNonlinearStamp(NonlinearStamp{
                    &sDim,
                    [](void* raw, std::span<const double> x, std::span<double> f, std::span<double> j) noexcept -> bool {
                        const std::size_t dim = *static_cast<const std::size_t*>(raw);
                        for (std::size_t i = 0; i < dim; ++i) {
                            f[i] += 1e-18 * x[i];
                            j[i * dim + i] += 1e-18;
                        }
                        return true;
                    }});
            }
            assert(mna.prepare(3, dt, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        };

        std::size_t vInWb = 0, vInFull = 0;
        setupRlDiode(wb, diodeWb, vInWb, false);
        setupRlDiode(full, diodeFull, vInFull, true);
        assert(wb.solveDc() == SolveStatus::Ok);
        assert(full.solveDc() == SolveStatus::Ok);

        for (int n = 1; n <= 40; ++n) {
            const double vin = 8.0 * std::sin(0.15 * n);
            assert(wb.setVoltageSourceValue(vInWb, vin));
            assert(full.setVoltageSourceValue(vInFull, vin));
            const double stepDt = (n >= 10 && n <= 15) ? (dt / 4.0) : dt;
            assert(wb.stepTransient(stepDt) == SolveStatus::Ok);
            assert(full.stepTransient(stepDt) == SolveStatus::Ok);
            assert(wb.isWoodburyActive());
            assert(!full.isWoodburyActive());
            assert(approxEqual(wb.inductorCurrent(0), full.inductorCurrent(0), 1e-11));
            assert(approxEqual(wb.nodeVoltage(3), full.nodeVoltage(3), 1e-11));
        }
    }

    // 3. Singular A_lin in DC OP (open coupling capacitor to diode with only nonlinear gmin to ground):
    //    DC OP falls back seamlessly to full Newton (isWoodburyActive == false), then transient activates Woodbury.
    {
        LinearMna capCoupled;
        const auto vin = capCoupled.addVoltageSource(1, 0, 5.0);
        capCoupled.addResistor(1, 2, 1000.0);
        capCoupled.addCapacitor(2, 3, 1e-6); // Blocks DC to node 3!
        SmoothPowerDiode diode{};
        diode.anodeIdx = 2; // node 3
        diode.cathodeIdx = LinearMna::kInvalidIndex;
        diode.dim = 4;
        capCoupled.addNonlinearStamp(NonlinearStamp{&diode, SmoothPowerDiode::stamp});
        assert(capCoupled.prepare(3, 1e-5, IntegrationMethod::Trapezoidal) == SolveStatus::Ok);
        assert(capCoupled.nonlinearPortCount() == 1);

        assert(capCoupled.solveDc() == SolveStatus::Ok);
        assert(!capCoupled.isWoodburyActive());
        assert(approxEqual(capCoupled.nodeVoltage(2), 5.0, 1e-12));
        assert(approxEqual(diode.evalIV(capCoupled.nodeVoltage(3)).first, 0.0, 1e-12));

        assert(capCoupled.setVoltageSourceValue(vin, 12.0));
        assert(capCoupled.stepTransient() == SolveStatus::Ok);
        assert(capCoupled.isWoodburyActive());
        assert(capCoupled.nodeVoltage(3) > 1.0);
    }

    // 4. Fallback cases: K == 0 and K > 32 both disable Woodbury cleanly.
    {
        LinearMna kZero;
        kZero.addVoltageSource(1, 0, 5.0);
        kZero.addResistor(1, 2, 1000.0);
        kZero.addResistor(2, 0, 1000.0);
        kZero.addNonlinearStamp(NonlinearStamp{
            nullptr,
            [](void*, std::span<const double>, std::span<double>, std::span<double>) noexcept -> bool {
                return true;
            }});
        assert(kZero.prepare(2, 1e-4) == SolveStatus::Ok);
        assert(kZero.nonlinearPortCount() == 0);
        assert(kZero.solveDc() == SolveStatus::Ok);
        assert(!kZero.isWoodburyActive());
        assert(approxEqual(kZero.nodeVoltage(2), 2.5, 1e-12));

        LinearMna kLarge;
        kLarge.addVoltageSource(1, 0, 10.0);
        for (std::size_t n = 1; n <= 36; ++n)
            kLarge.addResistor(n, n + 1, 100.0);
        kLarge.addResistor(37, 0, 100.0);
        struct ManyPorts {
            std::size_t dim;
        } mp{38};
        kLarge.addNonlinearStamp(NonlinearStamp{
            &mp,
            [](void* raw, std::span<const double> x, std::span<double> f, std::span<double> j) noexcept -> bool {
                const std::size_t dim = static_cast<const ManyPorts*>(raw)->dim;
                for (std::size_t i = 2; i < 37; ++i) { // 35 ports (> 32)
                    f[i] += 1e-4 * x[i];
                    j[i * dim + i] += 1e-4;
                }
                return true;
            }});
        assert(kLarge.prepare(37, 1e-4) == SolveStatus::Ok);
        assert(kLarge.nonlinearPortCount() == 35);
        assert(kLarge.solveDc() == SolveStatus::Ok);
        assert(!kLarge.isWoodburyActive());
    }
}

void testDeterministicTransientCycle()
{
    LinearMna mna;
    mna.addResistor(1, 0, 1.0);
    mna.addResistor(2, 0, 1.0);
    // With the linear resistor stamp, Newton alternates exactly between x = 0 and x = 1.
    mna.addNonlinearStamp({nullptr,
        [](void*, std::span<const double> x, std::span<double> f, std::span<double> j) noexcept {
            f[0] += x[0] * x[0] * x[0] - 3.0 * x[0] + 2.0;
            j[0] += 3.0 * x[0] * x[0] - 3.0;
            return true;
        }});
    assert(mna.prepare(2, 1.0 / 48000.0) == SolveStatus::Ok);
    auto cfg = mna.newtonConfig();
    cfg.maxIterations = 20;
    mna.setNewtonConfig(cfg);
    assert(mna.stepTransient() == SolveStatus::ConvergenceFailed);
    assert(mna.isWoodburyActive() && mna.lastIterationCount() == cfg.maxIterations);

    cfg.detectRepeatedTransientStates = true;
    mna.setNewtonConfig(cfg);
    assert(mna.stepTransient() == SolveStatus::ConvergenceFailed);
    assert(mna.lastIterationCount() < cfg.maxIterations);
    assert(exactEqual(mna.nodeVoltage(1), 0.0));
}

} // namespace

int main()
{
    testDcDividerAndMultiLoop();
    testRcLowPassStepAndSine();
    testRcHighPassStepAndSine();
    testNgspiceRcComparison();
    testSingularityAndContainment();
    testZeroAllocationsAndNonlinearStampHook();
    testNonlinearDcAndTransientConvergence();
    testStepLimitingFromFarInitialGuess();
    testSetResistorValueAndConfigValidation();
    testConvergenceFailedAndCallbackRollback();
    testZeroAllocationsWithActiveNonlinearStamps();
    testDcInductorShortAndNonlinearCompat();
    testRlTransientStepAndResetState();
    testVccsAndTransformerReflection();
    testWoodburyOptimizationAndParity();
    testDeterministicTransientCycle();
    std::cout << "All LinearMna tests passed.\n";
    return 0;
}
