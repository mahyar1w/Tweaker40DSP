#include "Amp/PowerAmpStage.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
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

using tweaker40::amp::ImpedanceTap;
using tweaker40::amp::PowerAmpControls;
using tweaker40::amp::PowerAmpSchematicValues;
using tweaker40::amp::PowerAmpStage;
using tweaker40::amp::PowerAmpUncertainDefaults;
using tweaker40::amp::PowerMode;
using tweaker40::circuit::SolveStatus;

struct SteadyStateMetrics {
    double peakPos = 0.0;
    double peakNeg = 0.0;
    double h1Mag = 0.0;
    double h2Mag = 0.0;
    double h3Mag = 0.0;
    double minBPlusOtCt = 1e9;
    double maxBPlusOtCt = -1e9;
    std::size_t maxIterations = 0;
};

SteadyStateMetrics measureSteadyStateSine(PowerAmpStage& stage,
                                          double peakVolts,
                                          double freqHz,
                                          double sampleRateHz,
                                          std::size_t settleCycles,
                                          std::size_t measureCycles)
{
    const std::size_t samplesPerCycle = static_cast<std::size_t>(std::llround(sampleRateHz / freqHz));
    assert(samplesPerCycle >= 16);
    const std::size_t settleSamples = settleCycles * samplesPerCycle;
    const std::size_t measureSamples = measureCycles * samplesPerCycle;
    const double dt = 1.0 / sampleRateHz;
    const double omega = 2.0 * std::numbers::pi * freqHz;

    SteadyStateMetrics m{};
    m.peakPos = -1e9;
    m.peakNeg = 1e9;

    double c1 = 0.0, s1 = 0.0;
    double c2 = 0.0, s2 = 0.0;
    double c3 = 0.0, s3 = 0.0;

    for (std::size_t i = 1; i <= settleSamples + measureSamples; ++i) {
        const double t = static_cast<double>(i) * dt;
        const double vin = peakVolts * std::sin(omega * t);
        double vout = 0.0;
        assert(stage.processSample(vin, vout) == SolveStatus::Ok);
        assert(stage.lastConverged());
        assert(std::isfinite(vout));
        m.maxIterations = std::max(m.maxIterations, stage.lastIterations());

        if (i > settleSamples) {
            m.peakPos = std::max(m.peakPos, vout);
            m.peakNeg = std::min(m.peakNeg, vout);
            m.minBPlusOtCt = std::min(m.minBPlusOtCt, stage.bPlusOtCtVolts());
            m.maxBPlusOtCt = std::max(m.maxBPlusOtCt, stage.bPlusOtCtVolts());

            const double phase = omega * t;
            c1 += vout * std::cos(phase);
            s1 += vout * std::sin(phase);
            c2 += vout * std::cos(2.0 * phase);
            s2 += vout * std::sin(2.0 * phase);
            c3 += vout * std::cos(3.0 * phase);
            s3 += vout * std::sin(3.0 * phase);
        }
    }

    const double scale = 2.0 / static_cast<double>(measureSamples);
    m.h1Mag = scale * std::hypot(c1, s1);
    m.h2Mag = scale * std::hypot(c2, s2);
    m.h3Mag = scale * std::hypot(c3, s3);
    return m;
}

struct NgspiceDcValues {
    double bPlusOtCt = 0.0;
    double bPlusScreen = 0.0;
    double bPlusPi = 0.0;
    double v4aP = 0.0;
    double v4bP = 0.0;
    double piK = 0.0;
    double piTail = 0.0;
    double piNfb = 0.0;
    double v1G1 = 0.0;
    double v2G1 = 0.0;
    double paK = 0.0;
    double spkOut = 0.0;
};

NgspiceDcValues runNgspiceReferenceDc(const char* cirPath)
{
    std::string cmd = std::string("ngspice -b ") + cirPath + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    assert(pipe != nullptr);
    std::string out;
    std::array<char, 512> buf{};
    while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr)
        out += buf.data();
    const int rc = pclose(pipe);
    assert(rc == 0);

    NgspiceDcValues d{};
    auto parseKey = [](const std::string& line, const char* key, double& dst, bool& got) {
        if (line.rfind(key, 0) == 0) {
            const auto eq = line.find('=');
            if (eq != std::string::npos) {
                std::istringstream iss(line.substr(eq + 1));
                if (iss >> dst)
                    got = true;
            }
        }
    };

    bool g1 = false, g2 = false, g3 = false, g4 = false, g5 = false, g6 = false;
    bool g7 = false, g8 = false, g9 = false, g10 = false, g11 = false, g12 = false;
    std::istringstream lines(out);
    std::string line;
    while (std::getline(lines, line)) {
        parseKey(line, "v(b_plus_ot_ct)", d.bPlusOtCt, g1);
        parseKey(line, "v(b_plus_screen)", d.bPlusScreen, g2);
        parseKey(line, "v(b_plus_pi)", d.bPlusPi, g3);
        parseKey(line, "v(v4a_p)", d.v4aP, g4);
        parseKey(line, "v(v4b_p)", d.v4bP, g5);
        parseKey(line, "v(pi_k)", d.piK, g6);
        parseKey(line, "v(pi_tail)", d.piTail, g7);
        parseKey(line, "v(pi_nfb)", d.piNfb, g8);
        parseKey(line, "v(v1_g1)", d.v1G1, g9);
        parseKey(line, "v(v2_g1)", d.v2G1, g10);
        parseKey(line, "v(pa_k)", d.paK, g11);
        parseKey(line, "v(spk_out)", d.spkOut, g12);
    }
    assert(g1 && g2 && g3 && g4 && g5 && g6 && g7 && g8 && g9 && g10 && g11 && g12);
    return d;
}

void testDcOperatingPoint()
{
    for (PowerMode mode : {PowerMode::Vintage, PowerMode::Modern}) {
        PowerAmpControls c{};
        c.mode = mode;

        PowerAmpStage stage;
        assert(stage.prepare(48000.0, c) == SolveStatus::Ok);
        assert(stage.lastConverged());
        assert(stage.lastNonFiniteCount() == 0);

        // B+ sag chain monotonic drops
        assert(stage.bPlusOtCtVolts() < PowerAmpUncertainDefaults::kHvRawVolts);
        assert(stage.bPlusScreenVolts() < stage.bPlusOtCtVolts());
        assert(stage.bPlusPiVolts() < stage.bPlusScreenVolts());
        assert(stage.bPlusOtCtVolts() > 430.0 && stage.bPlusOtCtVolts() < 444.0);
        assert(stage.bPlusScreenVolts() > 420.0 && stage.bPlusScreenVolts() < 438.0);
        assert(stage.bPlusPiVolts() > 405.0 && stage.bPlusPiVolts() < 425.0);

        // V-4 LTP PI plates & tail
        assert(stage.v4aPlateVolts() > 250.0 && stage.v4aPlateVolts() < 310.0);
        assert(stage.v4bPlateVolts() > 240.0 && stage.v4bPlateVolts() < 305.0);
        assert(stage.piCathodeVolts() > stage.piTailVolts());
        assert(stage.piTailVolts() > stage.piNfbVolts());
        assert(stage.piNfbVolts() > 10.0 && stage.piNfbVolts() < 20.0);

        // V-1 / V-2 grids ~ -43V, cathode sense current ~ 60-120 mA total, near-zero DC on SPK_OUT
        assert(std::abs(stage.v1Grid1Volts() - PowerAmpUncertainDefaults::kBiasVolts) < 1e-4);
        assert(std::abs(stage.v2Grid1Volts() - PowerAmpUncertainDefaults::kBiasVolts) < 1e-4);
        const double totalCathodeMa = (stage.cathodeSenseVolts() / PowerAmpSchematicValues::kR12Ohms) * 1000.0;
        assert(totalCathodeMa > 60.0 && totalCathodeMa < 120.0);
        assert(std::abs(stage.speakerOutVolts()) < 1e-9);

        const char* cirPath = (mode == PowerMode::Vintage)
                                  ? "CircuitData/Spice/power_amp_vintage.cir"
                                  : "CircuitData/Spice/power_amp_modern.cir";
        const NgspiceDcValues ref = runNgspiceReferenceDc(cirPath);

        const double maxErrV = std::max({
            std::abs(stage.bPlusOtCtVolts() - ref.bPlusOtCt),
            std::abs(stage.bPlusScreenVolts() - ref.bPlusScreen),
            std::abs(stage.bPlusPiVolts() - ref.bPlusPi),
            std::abs(stage.v4aPlateVolts() - ref.v4aP),
            std::abs(stage.v4bPlateVolts() - ref.v4bP),
            std::abs(stage.piCathodeVolts() - ref.piK),
            std::abs(stage.piTailVolts() - ref.piTail),
            std::abs(stage.piNfbVolts() - ref.piNfb),
            std::abs(stage.v1Grid1Volts() - ref.v1G1),
            std::abs(stage.v2Grid1Volts() - ref.v2G1),
            std::abs(stage.cathodeSenseVolts() - ref.paK),
            std::abs(stage.speakerOutVolts() - ref.spkOut),
        });

        std::cout << "DC [" << (mode == PowerMode::Vintage ? "VINTAGE" : "MODERN")
                  << "] B+_OT=" << stage.bPlusOtCtVolts()
                  << " B+_SCR=" << stage.bPlusScreenVolts()
                  << " B+_PI=" << stage.bPlusPiVolts()
                  << " Ik=" << totalCathodeMa << " mA"
                  << " Vspk=" << stage.speakerOutVolts()
                  << " max|dV|=" << maxErrV * 1000.0 << " mV\n";

        assert(maxErrV < 1e-4);
    }
}

void testVintageVsModernGainUplift()
{
    constexpr double kSampleRate = 96000.0;
    constexpr double kInputPeak = 0.25;
    const std::array<double, 3> freqs{60.0, 1000.0, 5000.0};

    for (double f : freqs) {
        PowerAmpStage vintStage;
        PowerAmpControls vc{};
        vc.mode = PowerMode::Vintage;
        assert(vintStage.prepare(kSampleRate, vc) == SolveStatus::Ok);

        PowerAmpStage modStage;
        PowerAmpControls mc{};
        mc.mode = PowerMode::Modern;
        assert(modStage.prepare(kSampleRate, mc) == SolveStatus::Ok);

        const std::size_t settleCycles = (f < 200.0) ? 12 : 20;
        const std::size_t measureCycles = 4;
        const auto vm = measureSteadyStateSine(vintStage, kInputPeak, f, kSampleRate, settleCycles, measureCycles);
        const auto mm = measureSteadyStateSine(modStage, kInputPeak, f, kSampleRate, settleCycles, measureCycles);

        const double vGainDb = 20.0 * std::log10(vm.h1Mag / kInputPeak);
        const double mGainDb = 20.0 * std::log10(mm.h1Mag / kInputPeak);
        const double upliftDb = mGainDb - vGainDb;

        std::cout << "Gain @ " << f << " Hz: Vintage=" << vGainDb << " dB, Modern=" << mGainDb
                  << " dB (delta=+" << upliftDb << " dB)\n";
        assert(mm.h1Mag > vm.h1Mag);
        assert(upliftDb > 1.2);
    }

    // Live setControls switch Vintage -> Modern reproduces fresh Modern gain at 1 kHz.
    PowerAmpStage liveStage;
    assert(liveStage.prepare(kSampleRate, PowerAmpControls{.mode = PowerMode::Vintage}) == SolveStatus::Ok);
    assert(liveStage.setControls(PowerAmpControls{.mode = PowerMode::Modern}));
    const auto liveMod = measureSteadyStateSine(liveStage, kInputPeak, 1000.0, kSampleRate, 20, 4);
    const double liveModDb = 20.0 * std::log10(liveMod.h1Mag / kInputPeak);
    assert(liveModDb > 21.5);
}

void testPushPullClassAbOverdriveAndSag()
{
    constexpr double kSampleRate = 96000.0;
    PowerAmpStage stage;
    assert(stage.prepare(kSampleRate, PowerAmpControls{.mode = PowerMode::Modern}) == SolveStatus::Ok);
    const double idleBPlus = stage.bPlusOtCtVolts();

    const auto clean = measureSteadyStateSine(stage, 0.25, 1000.0, kSampleRate, 15, 4);
    assert(stage.resetToDc() == SolveStatus::Ok);
    const auto moderate = measureSteadyStateSine(stage, 2.0, 1000.0, kSampleRate, 20, 4);
    assert(stage.resetToDc() == SolveStatus::Ok);
    const auto heavy = measureSteadyStateSine(stage, 5.0, 1000.0, kSampleRate, 30, 4);

    const double cleanGain = clean.h1Mag / 0.25;
    const double heavyGain = heavy.h1Mag / 5.0;
    const double sagDropVolts = idleBPlus - heavy.minBPlusOtCt;

    std::cout << "Class AB Drive: cleanGain=" << cleanGain
              << " heavyGain=" << heavyGain
              << " mod(H2=" << moderate.h2Mag << ", H3=" << moderate.h3Mag << ")"
              << " heavy(H1=" << heavy.h1Mag << ", H2=" << heavy.h2Mag << ", H3=" << heavy.h3Mag << ")"
              << " B+_OT_CT_droop=" << sagDropVolts << " V\n";

    // Push-pull odd-harmonic dominance (3rd > 2nd) at moderate & heavy Class AB overdrive
    assert(moderate.h3Mag > moderate.h2Mag);
    assert(heavy.h3Mag > heavy.h2Mag);
    assert(heavy.h3Mag > 1.0);

    // Smooth gain compression (saturation limits heavy gain far below small-signal gain)
    assert(heavyGain < 0.65 * cleanGain);

    // Substantial B+ sag droop under heavy signal
    assert(sagDropVolts > 4.0);
}

void testImpedanceTapsResetAndNaNSafety()
{
    static_assert(noexcept(std::declval<PowerAmpStage&>().solveDcOperatingPoint()));
    static_assert(noexcept(std::declval<PowerAmpStage&>().resetToDc()));
    static_assert(noexcept(std::declval<PowerAmpStage&>().setControls(std::declval<const PowerAmpControls&>())));
    static_assert(noexcept(std::declval<PowerAmpStage&>().processSample(0.0)));
    static_assert(noexcept(std::declval<PowerAmpStage&>().processSample(0.0, std::declval<double&>())));
    static_assert(noexcept(std::declval<PowerAmpStage&>().processBlock(nullptr, nullptr, 0)));

    constexpr double kSampleRate = 48000.0;
    auto measureMatchedTap = [&](ImpedanceTap tap, double loadOhms) {
        PowerAmpStage s;
        PowerAmpControls c{};
        c.mode = PowerMode::Modern;
        c.impedanceTap = tap;
        c.speakerOhms = loadOhms;
        assert(s.prepare(kSampleRate, c) == SolveStatus::Ok);
        return measureSteadyStateSine(s, 0.25, 1000.0, kSampleRate, 20, 4);
    };

    const auto tap4 = measureMatchedTap(ImpedanceTap::Ohms4, 4.0);
    const auto tap8 = measureMatchedTap(ImpedanceTap::Ohms8, 8.0);
    const auto tap16 = measureMatchedTap(ImpedanceTap::Ohms16, 16.0);

    std::cout << "Matched Impedance Taps @ 0.25 Vpk 1 kHz: 4R=" << tap4.h1Mag
              << " V, 8R=" << tap8.h1Mag << " V, 16R=" << tap16.h1Mag << " V\n";
    assert(tap16.h1Mag > tap8.h1Mag && tap8.h1Mag > tap4.h1Mag);
    const double ratio16to8 = tap16.h1Mag / tap8.h1Mag;
    const double ratio8to4 = tap8.h1Mag / tap4.h1Mag;
    assert(ratio16to8 > 1.25 && ratio16to8 < 1.60);
    assert(ratio8to4 > 1.25 && ratio8to4 < 1.60);

    // Unprepared & invalid inputs
    PowerAmpStage uninit;
    double out = 42.0;
    assert(uninit.solveDcOperatingPoint() == SolveStatus::InvalidTopology);
    assert(uninit.resetToDc() == SolveStatus::InvalidTopology);
    assert(!uninit.setControls(PowerAmpControls{}));
    assert(uninit.processSample(0.0, out) == SolveStatus::InvalidTopology);
    assert(out == 0.0);
    assert(!uninit.lastConverged());

    PowerAmpStage bad;
    assert(bad.prepare(0.0) == SolveStatus::InvalidTopology);
    assert(bad.prepare(std::numeric_limits<double>::quiet_NaN()) == SolveStatus::NonFinite);
    assert(bad.prepare(kSampleRate, PowerAmpControls{.speakerOhms = -4.0}) == SolveStatus::InvalidTopology);

    // Block processing, live setControls zero-alloc, NaN containment, and resetToDc()
    PowerAmpStage stage;
    assert(stage.prepare(kSampleRate) == SolveStatus::Ok);
    const double dcOt = stage.bPlusOtCtVolts();
    const double dcCathode = stage.cathodeSenseVolts();

    assert(!stage.setControls(PowerAmpControls{.biasVolts = std::numeric_limits<double>::quiet_NaN()}));
    assert(!stage.setControls(PowerAmpControls{.primaryInductanceHenries = 20.0}));

#if TWEAKER40_HAS_MALLINFO2
    const auto before = mallinfo2();
#endif
    std::array<double, 128> inBlock{};
    std::array<double, 128> outBlock{};
    const double omega = 2.0 * std::numbers::pi * 1000.0;
    const double dt = 1.0 / kSampleRate;

    for (int block = 0; block < 16; ++block) {
        if (block == 4) {
            PowerAmpControls mc{};
            mc.mode = PowerMode::Modern;
            mc.impedanceTap = ImpedanceTap::Ohms4;
            mc.speakerOhms = 8.0;
            assert(stage.setControls(mc));
        } else if (block == 8) {
            PowerAmpControls mc{};
            mc.mode = PowerMode::Vintage;
            mc.impedanceTap = ImpedanceTap::Ohms16;
            mc.speakerOhms = 8.0;
            assert(stage.setControls(mc));
        }
        for (std::size_t i = 0; i < inBlock.size(); ++i) {
            const std::size_t idx = static_cast<std::size_t>(block) * inBlock.size() + i;
            inBlock[i] = 3.0 * std::sin(omega * (static_cast<double>(idx) * dt));
        }
        assert(stage.processBlock(inBlock.data(), outBlock.data(), inBlock.size()) == SolveStatus::Ok);
        assert(stage.lastConverged());
        for (double y : outBlock)
            assert(std::isfinite(y));
    }

    // Inject NaN & +Inf inside a block and verify containment + recovery
    std::array<double, 6> nanBlock{
        0.5,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        0.2,
        -0.2
    };
    std::array<double, 6> nanOut{};
    assert(stage.processBlock(nanBlock, nanOut) == SolveStatus::NonFinite);
    assert(stage.lastNonFiniteCount() == 3);
    assert(stage.lastConverged()); // Final two samples are valid and recover cleanly.
    for (double y : nanOut)
        assert(std::isfinite(y));

    // Single-argument processSample overload + NaN containment
    const double ySingle = stage.processSample(0.1);
    assert(std::isfinite(ySingle));
    assert(stage.lastConverged());
    const double yAfterNan = stage.processSample(std::numeric_limits<double>::quiet_NaN());
    assert(std::isfinite(yAfterNan));
    assert(!stage.lastConverged());
    assert(stage.lastNonFiniteCount() == 4);

#if TWEAKER40_HAS_MALLINFO2
    const auto after = mallinfo2();
    assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif

    // resetToDc() clears non-finite counter and restores exact DC equilibrium
    assert(stage.setControls(PowerAmpControls{}) );
    assert(stage.resetToDc() == SolveStatus::Ok);
    assert(stage.lastNonFiniteCount() == 0);
    assert(stage.lastConverged());
    assert(std::abs(stage.bPlusOtCtVolts() - dcOt) < 1e-8);
    assert(std::abs(stage.cathodeSenseVolts() - dcCathode) < 1e-8);
    assert(std::abs(stage.speakerOutVolts()) < 1e-9);
}

} // namespace

int main()
{
    testDcOperatingPoint();
    testVintageVsModernGainUplift();
    testPushPullClassAbOverdriveAndSag();
    testImpedanceTapsResetAndNaNSafety();
    std::cout << "All PowerAmpStage tests passed.\n";
    return 0;
}
