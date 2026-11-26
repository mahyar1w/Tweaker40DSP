#include "../SpiceTempNetlist.h"
#include "Amp/FxLoopStage.h"

#include <algorithm>
#include <array>
#include <cassert>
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

using S = tweaker40::amp::FxLoopSchematicValues;
using U = tweaker40::amp::FxLoopUncertainDefaults;
using tweaker40::amp::FxLoopControls;
using tweaker40::amp::FxLoopLevel;
using tweaker40::amp::FxLoopStage;
using tweaker40::circuit::SolveStatus;

std::string runCommandReadAll(const std::string& cmd)
{
    FILE* pipe = popen(cmd.c_str(), "r");
    assert(pipe != nullptr);
    std::string out;
    std::array<char, 512> buf{};
    while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr)
        out += buf.data();
    const int rc = pclose(pipe);
    if (rc != 0 || out.find("aborted") != std::string::npos)
        std::cerr << "ngspice failed:\n" << out << "\n";
    assert(rc == 0);
    assert(out.find("aborted") == std::string::npos);
    return out;
}

struct NgspiceFxDc {
    double v3BPlus = 0.0;
    double v3aG = 0.0;
    double v3aK = 0.0;
    double v3aKTap = 0.0;
    double v3bP = 0.0;
    double v3bG = 0.0;
    double v3bK = 0.0;
    double u2aOut = 0.0;
    double u2bOut = 0.0;
    double fxSendJack = 0.0;
    double piInFromFx = 0.0;
    double gain1kDb = 0.0;
    double send1kDb = 0.0;
};

NgspiceFxDc parseNgspiceDeck(const char* cirPath)
{
    const std::string text = runCommandReadAll(std::string("ngspice -b ") + cirPath + " 2>&1");
    NgspiceFxDc d{};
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
    bool g7 = false, g8 = false, g9 = false, g10 = false, g11 = false, g12 = false, g13 = false;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        parseKey(line, "v(v3_bplus)", d.v3BPlus, g1);
        parseKey(line, "v(v3a_g)", d.v3aG, g2);
        parseKey(line, "v(v3a_k)", d.v3aK, g3);
        parseKey(line, "v(v3a_k_tap)", d.v3aKTap, g4);
        parseKey(line, "v(v3b_p)", d.v3bP, g5);
        parseKey(line, "v(v3b_g)", d.v3bG, g6);
        parseKey(line, "v(v3b_k)", d.v3bK, g7);
        parseKey(line, "v(u2a_out)", d.u2aOut, g8);
        parseKey(line, "v(u2b_out)", d.u2bOut, g9);
        parseKey(line, "v(fx_send_jack)", d.fxSendJack, g10);
        parseKey(line, "v(pi_in_from_fx)", d.piInFromFx, g11);
        parseKey(line, "gain_1khz", d.gain1kDb, g12);
        parseKey(line, "send_1khz", d.send1kDb, g13);
    }
    assert(g1 && g2 && g3 && g4 && g5 && g6 && g7 && g8 && g9 && g10 && g11 && g12 && g13);
    return d;
}

std::vector<double> runNgspiceUniformTransient(const FxLoopControls& c,
                                               double peakVolts,
                                               double freqHz,
                                               double sampleRateHz,
                                               double durationSec)
{
    const SpiceTempNetlist netlistFile;
    const char* path = netlistFile.path();

    const double dt = 1.0 / sampleRateHz;
    const double maxStep = 0.5 * dt;
    const double rl1 = c.loopActive ? S::kSwitchOpenOhms : S::kSwitchClosedOhms;
    const double sw1 = (c.level == FxLoopLevel::Instrument) ? S::kSwitchClosedOhms : S::kSwitchOpenOhms;
    const double u3 = c.muted ? U::kU3MutedOhms : U::kU3UnmutedOhms;

    std::ostringstream oss;
    oss << std::setprecision(15)
        << "Tweaker40 FxLoop Transient\n"
        << ".subckt TRIODE_12AX7_KOREN P G K PARAMS: MU=100.0 EX=1.4 KG1=1060.0 KP=600.0 KVB=300.0 RGI=2000.0 VG0=0.2 GMIN=1e-12\n"
        << ".func softplus(u) { (u > 40) ? u : ln(1 + exp(max(-60, min(40, u)))) }\n"
        << ".func uval(vpk, vgk) { KP * (1.0/MU + vgk / sqrt(KVB + vpk*vpk)) }\n"
        << ".func e1val(vpk, vgk) { (vpk / KP) * softplus(uval(vpk, vgk)) }\n"
        << ".func e1pos(vpk, vgk) { 0.5 * (e1val(vpk, vgk) + sqrt(e1val(vpk, vgk)*e1val(vpk, vgk) + 1e-14)) }\n"
        << ".func vgpos(vgk) { 0.5 * ((vgk - VG0) + sqrt((vgk - VG0)*(vgk - VG0) + 1e-12)) }\n"
        << "Bp P K I = (2.0 / KG1) * pwr(e1pos(V(P,K), V(G,K)), EX) + GMIN * V(P,K)\n"
        << "Bg G K I = (1.0 / RGI) * pwr(vgpos(V(G,K)), 1.5) + GMIN * V(G,K)\n"
        << ".ends TRIODE_12AX7_KOREN\n"
        << ".subckt OPAMP_NE5532 INP INN OUT REF\n"
        << "B_OUT OUT REF I = (V(OUT,REF) - 16.0*tanh((1e5/16.0)*V(INP,INN))) / 50.0 + 1e-12*V(OUT,REF)\n"
        << "R_IN INP INN 1e12\n"
        << ".ends OPAMP_NE5532\n"
        << "V_BPLUS_PI b_plus_pi 0 DC " << c.bPlusPiVolts << "\n"
        << "R28 b_plus_pi v3_bplus " << S::kR28Ohms << "\n"
        << "C25 v3_bplus 0 " << S::kC25Farads << "\n"
        << "V_BIAS18 bias18 0 DC " << c.opAmpBiasVolts << "\n"
        << "Vin fx_in 0 SIN(0 " << peakVolts << " " << freqHz << ")\n"
        << "R58 fx_in fx_mute_node " << S::kR58Ohms << "\n"
        << "R_U3_MUTE fx_mute_node 0 " << u3 << "\n"
        << "C36 fx_mute_node v3a_g " << S::kC36Farads << "\n"
        << "XV3A v3_bplus v3a_g v3a_k TRIODE_12AX7_KOREN\n"
        << "R40 v3a_k v3a_k_tap " << S::kR40Ohms << "\n"
        << "R66 v3a_k_tap 0 " << S::kR66Ohms << "\n"
        << "R60 v3a_g v3a_k_tap " << S::kR60Ohms << "\n"
        << "C26 v3a_k fx_send_raw " << S::kC26Farads << "\n"
        << "R29 fx_send_raw rl1_3r " << S::kR29Ohms << "\n"
        << "R_RL1_R rl1_3r fx_sum " << rl1 << "\n"
        << "R_RL1_L fx_send_div 0 " << rl1 << "\n"
        << "R23 fx_send_raw fx_send_div " << S::kR23Ohms << "\n"
        << "R11 fx_send_div 0 " << S::kR11Ohms << "\n"
        << "R18 fx_send_div sw1_lvl " << S::kR18Ohms << "\n"
        << "R_SW1_LVL sw1_lvl 0 " << sw1 << "\n"
        << "C8 fx_send_div u2a_in_r1 " << S::kC8Farads << "\n"
        << "R1 u2a_in_r1 0 " << S::kR1Ohms << "\n"
        << "R6 u2a_in_r1 u2a_inp " << S::kR6Ohms << "\n"
        << "XU2A u2a_inp u2a_out u2a_out 0 OPAMP_NE5532\n"
        << "R4 u2a_out u2a_r4_c1 " << S::kR4Ohms << "\n"
        << "C1 u2a_r4_c1 fx_send_jack " << S::kC1Farads << "\n"
        << "R17 fx_send_jack 0 " << S::kR17Ohms << "\n"
        << "R_LOOP_PATCH fx_send_jack fx_ret_jack " << U::kLoopPatchOhms << "\n"
        << "R19 fx_ret_jack fx_ret_in " << S::kR19Ohms << "\n"
        << "R20 fx_ret_in 0 " << S::kR20Ohms << "\n"
        << "C15 fx_ret_in u2b_in_r9 " << S::kC15Farads << "\n"
        << "R9 u2b_in_r9 bias18 " << S::kR9Ohms << "\n"
        << "R13 u2b_in_r9 u2b_inp " << S::kR13Ohms << "\n"
        << "XU2B u2b_inp u2b_inn u2b_out bias18 OPAMP_NE5532\n"
        << "R10 u2b_inn u2b_r10_c4 " << S::kR10Ohms << "\n"
        << "C4 u2b_r10_c4 0 " << S::kC4Farads << "\n"
        << "R14 u2b_inn u2b_out " << S::kR14Ohms << "\n"
        << "C14 u2b_inn u2b_out " << S::kC14Farads << "\n"
        << "R16 u2b_out 0 " << S::kR16Ohms << "\n"
        << "C18 u2b_out u2b_out_ac " << S::kC18Farads << "\n"
        << "R39 u2b_out_ac 0 " << S::kR39Ohms << "\n"
        << "R48 u2b_out_ac fx_sum " << S::kR48Ohms << "\n"
        << "C35 fx_sum v3b_g " << S::kC35Farads << "\n"
        << "R54 v3b_g 0 " << S::kR54Ohms << "\n"
        << "XV3B v3b_p v3b_g v3b_k TRIODE_12AX7_KOREN\n"
        << "R57 v3b_k 0 " << S::kR57Ohms << "\n"
        << "C45 v3b_k 0 " << S::kC45Farads << "\n"
        << "R36 v3_bplus v3b_p " << S::kR36Ohms << "\n"
        << "C30 v3b_p fx_out_atten " << S::kC30Farads << "\n"
        << "R47 fx_out_atten fx_sum " << S::kR47Ohms << "\n"
        << "C32 fx_out_atten fx_sum " << S::kC32Farads << "\n"
        << "R51 fx_out_atten pi_in_from_fx " << S::kR51Ohms << "\n"
        << "R_PI_LOAD pi_in_from_fx 0 " << U::kDefaultPiLoadOhms << "\n"
        << ".options method=trap\n"
        << ".control\n"
        << "set noaskquit\n"
        << "set numdgt=10\n"
        << "set width=240\n"
        << "tran " << dt << " " << durationSec << " 0 " << maxStep << "\n"
        << "linearize\n"
        << "print time v(pi_in_from_fx)\n"
        << "quit\n"
        << ".endc\n"
        << ".end\n";

    {
        std::ofstream ofs(path);
        assert(ofs.is_open());
        ofs << oss.str();
    }

    const std::string out = runCommandReadAll(std::string("ngspice -b ") + path + " 2>&1");
    std::vector<double> samples;
    std::istringstream lines(out);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream iss(line);
        std::string idxTok;
        if (!(iss >> idxTok))
            continue;
        bool digits = !idxTok.empty();
        for (char ch : idxTok) {
            if (ch < '0' || ch > '9') {
                digits = false;
                break;
            }
        }
        if (!digits)
            continue;
        double t = 0.0, v = 0.0;
        if (iss >> t >> v)
            samples.push_back(v);
    }
    assert(samples.size() > 10);
    return samples;
}

struct SteadyGain {
    double outDb = 0.0;
    double sendDb = 0.0;
};

SteadyGain measureGain1kHz(const FxLoopControls& c, double peakVolts = 0.5)
{
    constexpr double kFs = 96000.0;
    constexpr double kFreq = 1000.0;
    FxLoopStage stage;
    assert(stage.prepare(kFs, c) == SolveStatus::Ok);

    const std::size_t spc = static_cast<std::size_t>(kFs / kFreq);
    const std::size_t settle = 8 * spc;
    const std::size_t measure = 4 * spc;
    const double dt = 1.0 / kFs;
    const double omega = 2.0 * std::numbers::pi * kFreq;

    double outCos = 0.0, outSin = 0.0;
    double sndCos = 0.0, sndSin = 0.0;
    for (std::size_t i = 1; i <= settle + measure; ++i) {
        const double t = static_cast<double>(i) * dt;
        const double vin = peakVolts * std::sin(omega * t);
        double vout = 0.0;
        assert(stage.processSample(vin, vout) == SolveStatus::Ok);
        assert(stage.lastConverged());
        if (i > settle) {
            const double phase = omega * t;
            outCos += vout * std::cos(phase);
            outSin += vout * std::sin(phase);
            const double vs = stage.sendJackVolts();
            sndCos += vs * std::cos(phase);
            sndSin += vs * std::sin(phase);
        }
    }

    const double scale = 2.0 / (static_cast<double>(measure) * peakVolts);
    const double outMag = scale * std::hypot(outCos, outSin);
    const double sndMag = scale * std::hypot(sndCos, sndSin);
    return {
        20.0 * std::log10(std::max(outMag, 1e-12)),
        20.0 * std::log10(std::max(sndMag, 1e-12)),
    };
}

void testDcOperatingPointAndTransientVsNgspice()
{
    struct ModeCase {
        const char* name;
        FxLoopControls controls;
        const char* cirPath;
    };

    const std::vector<ModeCase> cases{
        {"BYPASS", FxLoopControls{.loopActive = false, .level = FxLoopLevel::Instrument, .muted = false},
         "CircuitData/Spice/fx_loop_bypass.cir"},
        {"ACTIVE_INST", FxLoopControls{.loopActive = true, .level = FxLoopLevel::Instrument, .muted = false},
         "CircuitData/Spice/fx_loop_active_inst.cir"},
        {"ACTIVE_LINE", FxLoopControls{.loopActive = true, .level = FxLoopLevel::Line, .muted = false},
         "CircuitData/Spice/fx_loop_active_line.cir"},
    };

    for (const auto& mc : cases) {
        FxLoopStage stage;
        assert(stage.prepare(96000.0, mc.controls) == SolveStatus::Ok);
        assert(stage.lastConverged());

        const NgspiceFxDc ref = parseNgspiceDeck(mc.cirPath);
        const double maxDcErr = std::max({
            std::abs(stage.v3BPlusVolts() - ref.v3BPlus),
            std::abs(stage.v3aGridVolts() - ref.v3aG),
            std::abs(stage.v3aCathodeVolts() - ref.v3aK),
            std::abs(stage.v3aTapVolts() - ref.v3aKTap),
            std::abs(stage.v3bPlateVolts() - ref.v3bP),
            std::abs(stage.v3bGridVolts() - ref.v3bG),
            std::abs(stage.v3bCathodeVolts() - ref.v3bK),
            std::abs(stage.sendJackVolts() - ref.fxSendJack),
            std::abs(stage.outputVolts() - ref.piInFromFx),
        });
        std::cout << "FX DC [" << mc.name << "] V3_B+=" << stage.v3BPlusVolts()
                  << " V3A_K=" << stage.v3aCathodeVolts()
                  << " V3B_P=" << stage.v3bPlateVolts()
                  << " V3B_K=" << stage.v3bCathodeVolts()
                  << " max|dV|=" << maxDcErr << " V\n";
        assert(maxDcErr <= 5e-3);

        // Transient NRMSE vs ngspice at 96 kHz, 1 kHz, 0.5 Vpk, 6 ms
        const auto ngSamples = runNgspiceUniformTransient(mc.controls, 0.5, 1000.0, 96000.0, 0.006);
        double sumSqErr = 0.0;
        double sumSqRef = 0.0;
        const double dt = 1.0 / 96000.0;
        const double omega = 2.0 * std::numbers::pi * 1000.0;
        for (std::size_t i = 1; i < ngSamples.size(); ++i) {
            const double vin = 0.5 * std::sin(omega * (static_cast<double>(i) * dt));
            double vout = 0.0;
            assert(stage.processSample(vin, vout) == SolveStatus::Ok);
            const double err = vout - ngSamples[i];
            sumSqErr += err * err;
            sumSqRef += ngSamples[i] * ngSamples[i];
        }
        const double nrmse = std::sqrt(sumSqErr / std::max(sumSqRef, 1e-24));
        std::cout << "FX Tran [" << mc.name << "] NRMSE=" << (nrmse * 100.0) << "%\n";
        assert(nrmse < 0.01);
    }
}

void testGainsSendLevelsAndMute()
{
    const auto byp = measureGain1kHz(FxLoopControls{.loopActive = false, .level = FxLoopLevel::Instrument, .muted = false});
    const auto inst = measureGain1kHz(FxLoopControls{.loopActive = true, .level = FxLoopLevel::Instrument, .muted = false});
    const auto line = measureGain1kHz(FxLoopControls{.loopActive = true, .level = FxLoopLevel::Line, .muted = false});
    const auto muted = measureGain1kHz(FxLoopControls{.loopActive = false, .level = FxLoopLevel::Instrument, .muted = true});

    const double sendBoostDb = line.sendDb - inst.sendDb;
    const double muteDeltaDb = byp.outDb - muted.outDb;

    std::cout << "FX 1kHz Gains: BYPASS=" << byp.outDb << " dB (send=" << byp.sendDb
              << " dB), INST=" << inst.outDb << " dB (send=" << inst.sendDb
              << " dB), LINE=" << line.outDb << " dB (send=" << line.sendDb
              << " dB, boost=+" << sendBoostDb << " dB), MUTED=" << muted.outDb
              << " dB (delta=" << muteDeltaDb << " dB)\n";

    assert(std::abs(byp.outDb - (-0.7936)) < 0.08);
    assert(byp.sendDb < -120.0);
    assert(std::abs(inst.outDb - (-1.6343)) < 0.08);
    assert(std::abs(inst.sendDb - (-21.7410)) < 0.08);
    assert(std::abs(line.sendDb - (-5.9365)) < 0.08);
    assert(std::abs(sendBoostDb - 15.8045) < 0.08);
    assert(std::abs(line.outDb - 14.1702) < 0.08);
    // U3_R_MUTED = 100 Ohm (fx_loop_v1.json) behind R58 = 10k yields ~40.08 dB mute delta (-40.88 dB total).
    assert(muteDeltaDb > 40.0);
}

void testSagCouplingZeroAllocAndContainment()
{
    static_assert(noexcept(std::declval<FxLoopStage&>().solveDcOperatingPoint()));
    static_assert(noexcept(std::declval<FxLoopStage&>().resetToDc()));
    static_assert(noexcept(std::declval<FxLoopStage&>().setControls(std::declval<const FxLoopControls&>())));
    static_assert(noexcept(std::declval<FxLoopStage&>().setBPlusPiVolts(400.0)));
    static_assert(noexcept(std::declval<FxLoopStage&>().processSample(0.0, std::declval<double&>())));
    static_assert(noexcept(std::declval<FxLoopStage&>().processBlock(
        std::declval<std::span<const double>>(), std::declval<std::span<double>>())));

    // Live B+ sag tracking + zero heap allocations via mallinfo2()
    {
        FxLoopStage stage;
        assert(stage.prepare(48000.0) == SolveStatus::Ok);
        const double nominalV3BPlus = stage.v3BPlusVolts();
        assert(stage.setBPlusPiVolts(370.0));
        assert(stage.solveDcOperatingPoint() == SolveStatus::Ok);
        assert(stage.v3BPlusVolts() < nominalV3BPlus - 30.0);
        assert(stage.resetToDc() == SolveStatus::Ok);

        std::array<double, 256> inBuf{};
        std::array<double, 256> outBuf{};
        const double omega = 2.0 * std::numbers::pi * 1000.0;
        const double dt = 1.0 / 48000.0;
        for (std::size_t i = 0; i < inBuf.size(); ++i)
            inBuf[i] = 0.5 * std::sin(omega * (static_cast<double>(i) * dt));

#if TWEAKER40_HAS_MALLINFO2
        const auto before = mallinfo2();
#endif
        assert(stage.setControls(FxLoopControls{.loopActive = true, .level = FxLoopLevel::Instrument, .muted = false}));
        assert(stage.setBPlusPiVolts(410.0));
        assert(stage.processBlock(inBuf, outBuf) == SolveStatus::Ok);
        assert(stage.setControls(FxLoopControls{.loopActive = true, .level = FxLoopLevel::Line, .muted = false}));
        assert(stage.processBlock(inBuf.data(), outBuf.data(), outBuf.size()) == SolveStatus::Ok);
        assert(stage.resetToDc() == SolveStatus::Ok);
#if TWEAKER40_HAS_MALLINFO2
        const auto after = mallinfo2();
        assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
        for (double v : outBuf)
            assert(std::isfinite(v));
    }

    // Error containment
    {
        FxLoopStage uninit;
        double y = 1.0;
        assert(!uninit.isPrepared());
        assert(uninit.solveDcOperatingPoint() == SolveStatus::InvalidTopology);
        assert(uninit.resetToDc() == SolveStatus::InvalidTopology);
        assert(!uninit.setControls(FxLoopControls{}));
        assert(!uninit.setBPlusPiVolts(400.0));
        assert(uninit.processSample(0.0, y) == SolveStatus::InvalidTopology);
        assert(y == 0.0);

        FxLoopStage stage;
        assert(stage.prepare(0.0) == SolveStatus::InvalidTopology);
        assert(stage.prepare(std::numeric_limits<double>::quiet_NaN()) == SolveStatus::NonFinite);
        assert(stage.prepare(48000.0) == SolveStatus::Ok);
        assert(!stage.setBPlusPiVolts(-10.0));
        assert(!stage.setControls(FxLoopControls{.opAmpBiasVolts = std::numeric_limits<double>::quiet_NaN()}));

        assert(stage.processSample(0.25, y) == SolveStatus::Ok);
        const double safeY = y;
        assert(stage.processSample(std::numeric_limits<double>::quiet_NaN(), y) == SolveStatus::NonFinite);
        assert(y == safeY);
        assert(stage.lastNonFiniteCount() == 1);
        assert(!stage.lastConverged());

        assert(stage.processSample(0.1, y) == SolveStatus::Ok);
        assert(stage.lastConverged());
        assert(std::isfinite(y));
    }
}

} // namespace

int main()
{
    testDcOperatingPointAndTransientVsNgspice();
    testGainsSendLevelsAndMute();
    testSagCouplingZeroAllocAndContainment();
    std::cout << "All FxLoopStage tests passed.\n";
    return 0;
}
