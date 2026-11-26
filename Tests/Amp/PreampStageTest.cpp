#include "../SpiceTempNetlist.h"
#include "Amp/PreampStage.h"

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

using S = tweaker40::amp::PreampSchematicValues;
using tweaker40::amp::PreampControls;
using tweaker40::amp::PreampStage;
using tweaker40::amp::VoicingMode;
using tweaker40::circuit::SolveStatus;

constexpr const char* kKorenSubckt =
    ".subckt TRIODE_12AX7_KOREN P G K params: mu=100 ex=1.4 kg1=1060 kp=600 kvb=300 rgi=2000 vgk0=0.2 gmin=1e-12\n"
    ".func koren_u(vpk, vgk) { kp*(1.0/mu + vgk/sqrt(kvb + vpk*vpk)) }\n"
    ".func koren_sp(u) { u > 40 ? u : log(1.0 + exp(max(-60.0, min(40.0, u)))) }\n"
    ".func koren_e1(vpk, vgk) { (vpk/kp) * koren_sp(koren_u(vpk, vgk)) }\n"
    ".func koren_e1p(e1) { 0.5*(e1 + sqrt(e1*e1 + 1e-14)) }\n"
    ".func koren_vg1(vgk) { 0.5*((vgk - vgk0) + sqrt((vgk - vgk0)*(vgk - vgk0) + 1e-12)) }\n"
    "Bp P K I={ (2.0/kg1) * pwr(koren_e1p(koren_e1(v(P,K), v(G,K))), ex) + gmin*v(P,K) }\n"
    "Bg G K I={ (1.0/rgi) * pwr(koren_vg1(v(G,K)), 1.5) + gmin*v(G,K) }\n"
    ".ends TRIODE_12AX7_KOREN\n";

constexpr const char* kOpAmpSubckt =
    ".subckt OPAMP_NE5532 INP INN OUT REF\n"
    "B_OUT OUT REF I = (V(OUT,REF) - 16.0*tanh((1e5/16.0)*V(INP,INN))) / 50.0 + 1e-12*V(OUT,REF)\n"
    "R_IN INP INN 1e12\n"
    ".ends OPAMP_NE5532\n";

double swOhms(bool closed)
{
    return closed ? S::kSwitchClosedOhms : S::kSwitchOpenOhms;
}

std::string buildCircuitBody(const PreampControls& c, const std::string& vinLine)
{
    const bool effectiveTight = c.tight && !c.deep;
    const double vr2Top = std::max(S::kPotMinLegOhms, (1.0 - c.gain) * S::kVr2TotalOhms);
    const double vr2Bot = std::max(S::kPotMinLegOhms, c.gain * S::kVr2TotalOhms);
    const double vr5Top = std::max(S::kPotMinLegOhms, (1.0 - c.treble) * S::kVr5TrebleTotalOhms);
    const double vr5Bot = std::max(S::kPotMinLegOhms, c.treble * S::kVr5TrebleTotalOhms);
    const double vr3Ohms = std::max(S::kPotMinLegOhms, c.bass * S::kVr3BassTotalOhms);
    const double vr4Ohms = std::max(S::kPotMinLegOhms, c.mid * S::kVr4MidTotalOhms);
    const double vr7Top = std::max(S::kPotMinLegOhms, (1.0 - c.master) * S::kVr7MasterTotalOhms);
    const double vr7Bot = std::max(S::kPotMinLegOhms, c.master * S::kVr7MasterTotalOhms);

    std::ostringstream oss;
    oss << std::setprecision(15);
    oss << kKorenSubckt << kOpAmpSubckt;
    oss << "Vbp bplus_main 0 DC " << c.bPlusMainVolts << "\n"
        << "Vin ch1_in 0 " << vinLine << "\n"
        << "Vbias18 bias18 0 DC " << S::kNominalPre2BiasVolts << "\n"
        << "R43 bplus_main bplus_v1 " << S::kR43Ohms << "\n"
        << "C44 bplus_v1 0 " << S::kC44Farads << "\n"
        << "C2 ch1_in tight_mid " << S::kC2Farads << "\n"
        << "C9 tight_mid tight_out " << S::kC9Farads << "\n"
        << "Rsw5 tight_mid tight_out " << swOhms(!effectiveTight) << "\n"
        << "R12 tight_out bright_in " << S::kR12Ohms << "\n"
        << "R11 bright_in bright_sw " << S::kR11Ohms << "\n"
        << "Rsw4 bright_in bright_sw " << swOhms(c.bright) << "\n"
        << "C12 bright_sw gain_out " << S::kC12Farads << "\n"
        << "Rvr2_top bright_in gain_out " << vr2Top << "\n"
        << "Rvr2_bot gain_out 0 " << vr2Bot << "\n"
        << "R21 gain_out 0 " << S::kR21Ohms << "\n"
        << "R25 gain_out v1a_grid_mid " << S::kR25Ohms << "\n"
        << "R24 v1a_grid_mid 0 " << (c.hot ? S::kR24HotOpenOhms : S::kR24CleanOhms) << "\n"
        << "R31 v1a_grid_mid v1a_grid " << S::kR31Ohms << "\n"
        << "R45 bplus_v1 v1a_plate " << S::kR45Ohms << "\n"
        << "C47 bplus_v1 v1a_plate " << S::kC47Farads << "\n"
        << "R38 v1a_cathode 0 " << S::kR38Ohms << "\n"
        << "C30 v1a_cathode v1a_cathode_byp " << S::kC30Farads << "\n"
        << "R18_v1a v1a_cathode_byp 0 " << (c.hot ? S::kSwitchClosedOhms : S::kR18CleanOhms) << "\n"
        << "XV1A v1a_plate v1a_grid v1a_cathode TRIODE_12AX7_KOREN\n"
        << "C45 v1a_plate v1a_v1b_cpl " << S::kC45Farads << "\n"
        << "R33 v1a_v1b_cpl v1b_grid " << S::kR33Ohms << "\n"
        << "R26 v1b_grid 0 " << S::kR26Ohms << "\n"
        << "C23 v1b_grid 0 " << S::kC23Farads << "\n"
        << "Rrl2 v1b_grid 0 " << (c.hot ? S::kR20HotOhms : S::kR27CleanOhms) << "\n"
        << "R40 bplus_v1 v1b_plate " << S::kR40Ohms << "\n"
        << "C40 bplus_v1 v1b_plate " << S::kC40Farads << "\n"
        << "R28 v1b_cathode 0 " << S::kR28Ohms << "\n"
        << "C28 v1b_cathode 0 " << S::kC28Farads << "\n"
        << "XV1B v1b_plate v1b_grid v1b_cathode TRIODE_12AX7_KOREN\n"
        << "C34 v1b_plate ts_in " << S::kC34Farads << "\n"
        << "R29 ts_in 0 " << S::kR29Ohms << "\n"
        << "R10 ts_in ts_slope_mid " << S::kR10Ohms << "\n"
        << "Rsw6_r10 ts_in ts_slope_mid " << swOhms(c.voicing == VoicingMode::BRIT) << "\n"
        << "R2 ts_slope_mid ts_low " << S::kR2Ohms << "\n"
        << "C10 ts_in ts_treble_mid " << S::kC10Farads << "\n"
        << "C5 ts_treble_mid ts_treble_out " << S::kC5Farads << "\n"
        << "Rsw6_c5 ts_treble_mid ts_treble_out " << swOhms(c.voicing == VoicingMode::BRIT) << "\n"
        << "C11 ts_treble_mid ts_c11_top " << S::kC11Farads << "\n"
        << "R9 ts_c11_top ts_treble_out " << S::kR9Ohms << "\n"
        << "Rsw6_c11 ts_c11_top ts_treble_out " << swOhms(c.voicing == VoicingMode::USA) << "\n"
        << "C3 ts_low ts_bass_top " << S::kC3Farads << "\n"
        << "C4 ts_low ts_mid_top " << S::kC4Farads << "\n"
        << "Rvr5_top ts_treble_out ts_out " << vr5Top << "\n"
        << "Rvr5_bot ts_out ts_bass_top " << vr5Bot << "\n"
        << "Rvr3 ts_bass_top ts_mid_top " << vr3Ohms << "\n"
        << "Rvr4 ts_mid_top 0 " << vr4Ohms << "\n"
        << "Rvr7_top ts_out master_out " << vr7Top << "\n"
        << "Rvr7_bot master_out 0 " << vr7Bot << "\n"
        << "R3 master_out 0 " << S::kR3Ohms << "\n"
        << "Rrl1_byp master_out out " << swOhms(!c.midCutEq) << "\n"
        << "Rrl1_in master_out pre2_eq_in " << swOhms(c.midCutEq) << "\n"
        << "Rrl1_in_gnd pre2_eq_in 0 " << swOhms(!c.midCutEq) << "\n"
        << "Rrl1_out pre2_eq_out out " << swOhms(c.midCutEq) << "\n"
        << "Rload out 0 " << S::kDefaultLoadOhms << "\n"
        << "R18_pre2 pre2_eq_in pre2_c9_l " << S::kPre2R18Ohms << "\n"
        << "C9_pre2 pre2_c9_l pre2_c9_r " << S::kPre2C9Farads << "\n"
        << "R21_pre2 pre2_c9_r bias18 " << S::kPre2R21Ohms << "\n"
        << "R20_pre2 pre2_c9_r ic1a_pos " << S::kPre2R20Ohms << "\n"
        << "XIC1A ic1a_pos ic1a_out ic1a_out bias18 OPAMP_NE5532\n"
        << "R19_pre2 ic1a_out pre2_r19_r " << S::kPre2R19Ohms << "\n"
        << "C8_pre2 pre2_r19_r notch_in " << S::kPre2C8Farads << "\n"
        << "R17_pre2 notch_in 0 " << S::kPre2R17Ohms << "\n"
        << "R12_pre2 notch_in notch_mid " << S::kPre2R12Ohms << "\n"
        << "R10_pre2 notch_mid notch_out " << S::kPre2R10Ohms << "\n"
        << "C6_pre2 notch_in notch_out " << S::kPre2C6Farads << "\n"
        << "C5_pre2 notch_mid pre2_c5_b " << S::kPre2C5Farads << "\n"
        << "R15_pre2 pre2_c5_b 0 " << S::kPre2R15Ohms << "\n"
        << "R9_pre2 notch_out 0 " << S::kPre2R9Ohms << "\n"
        << "C4_pre2 notch_out pre2_c4_r " << S::kPre2C4Farads << "\n"
        << "R16_pre2 pre2_c4_r bias18 " << S::kPre2R16Ohms << "\n"
        << "R13_pre2 pre2_c4_r ic1b_pos " << S::kPre2R13Ohms << "\n"
        << "XIC1B ic1b_pos ic1b_neg ic1b_out bias18 OPAMP_NE5532\n"
        << "R11_pre2 ic1b_neg ic1b_out " << S::kPre2R11Ohms << "\n"
        << "C3_pre2 ic1b_neg ic1b_out " << S::kPre2C3Farads << "\n"
        << "R7_pre2 ic1b_neg pre2_c1_t " << S::kPre2R7Ohms << "\n"
        << "C1_pre2 pre2_c1_t 0 " << S::kPre2C1Farads << "\n"
        << "R8_pre2 ic1b_out pre2_r8_r " << S::kPre2R8Ohms << "\n"
        << "C2_pre2 pre2_r8_r pre2_eq_out " << S::kPre2C2Farads << "\n"
        << "C7_pre2 pre2_eq_out 0 " << S::kPre2C7Farads << "\n"
        << "R14_pre2 pre2_eq_out 0 " << S::kPre2R14Ohms << "\n";
    return oss.str();
}

std::string runNgspice(const std::string& netlist)
{
    const SpiceTempNetlist netlistFile;
    const char* path = netlistFile.path();
    {
        std::ofstream ofs(path);
        assert(ofs.is_open());
        ofs << netlist;
    }

    FILE* pipe = popen((std::string("ngspice -b ") + path + " 2>&1").c_str(), "r");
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

struct DcSnapshot {
    double bPlusV1 = 0.0;
    double v1aPlate = 0.0;
    double v1aCathode = 0.0;
    double v1bPlate = 0.0;
    double v1bCathode = 0.0;
    double ic1aOut = 0.0;
    double ic1bOut = 0.0;
    double out = 0.0;
};

DcSnapshot runNgspiceDc(const PreampControls& c)
{
    std::ostringstream oss;
    oss << "Tweaker40 Preamp DC\n"
        << buildCircuitBody(c, "DC 0")
        << ".options reltol=1e-10 abstol=1e-14 vntol=1e-12\n"
        << ".control\n"
        << "set noaskquit\n"
        << "set numdgt=12\n"
        << "op\n"
        << "print v(bplus_v1) v(v1a_plate) v(v1a_cathode) v(v1b_plate) v(v1b_cathode) v(ic1a_out) v(ic1b_out) v(out)\n"
        << "quit\n"
        << ".endc\n"
        << ".end\n";

    const std::string text = runNgspice(oss.str());
    DcSnapshot s{};
    bool gBp = false, g1p = false, g1k = false, g2p = false, g2k = false, gOa = false, gOb = false, gO = false;
    auto parseVal = [](const std::string& line, const char* key, double& out, bool& got) {
        if (line.rfind(key, 0) == 0) {
            const auto eq = line.find('=');
            if (eq != std::string::npos) {
                std::istringstream iss(line.substr(eq + 1));
                if (iss >> out)
                    got = true;
            }
        }
    };
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        parseVal(line, "v(bplus_v1)", s.bPlusV1, gBp);
        parseVal(line, "v(v1a_plate)", s.v1aPlate, g1p);
        parseVal(line, "v(v1a_cathode)", s.v1aCathode, g1k);
        parseVal(line, "v(v1b_plate)", s.v1bPlate, g2p);
        parseVal(line, "v(v1b_cathode)", s.v1bCathode, g2k);
        parseVal(line, "v(ic1a_out)", s.ic1aOut, gOa);
        parseVal(line, "v(ic1b_out)", s.ic1bOut, gOb);
        parseVal(line, "v(out)", s.out, gO);
    }
    assert(gBp && g1p && g1k && g2p && g2k && gOa && gOb && gO);
    return s;
}

struct TranRow {
    double time = 0.0;
    double vOut = 0.0;
};

bool parseTranRow(const std::string& line, TranRow& out)
{
    std::istringstream iss(line);
    std::string idxToken;
    if (!(iss >> idxToken))
        return false;
    for (char ch : idxToken) {
        if (ch < '0' || ch > '9')
            return false;
    }
    return static_cast<bool>(iss >> out.time >> out.vOut);
}

std::vector<TranRow> runNgspiceUniformTransient(const PreampControls& c,
                                                double peakVolts,
                                                double freqHz,
                                                double dtSec,
                                                double stopSec,
                                                double maxStepSec)
{
    std::ostringstream vin;
    vin << std::setprecision(15) << "SIN(0 " << peakVolts << " " << freqHz << ")";

    std::ostringstream oss;
    oss << std::setprecision(15)
        << "Tweaker40 Preamp Transient\n"
        << buildCircuitBody(c, vin.str())
        << ".options method=trap\n"
        << ".control\n"
        << "set noaskquit\n"
        << "set numdgt=10\n"
        << "set width=240\n"
        << "tran " << dtSec << " " << stopSec << " 0 " << maxStepSec << "\n"
        << "linearize\n"
        << "print time v(out)\n"
        << "quit\n"
        << ".endc\n"
        << ".end\n";

    const std::string text = runNgspice(oss.str());
    std::vector<TranRow> rows;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        TranRow row{};
        if (parseTranRow(line, row))
            rows.push_back(row);
    }
    assert(rows.size() > 10);
    return rows;
}

struct ComparisonStats {
    double maxAbsErr = 0.0;
    double esr = 0.0;
    double cppMinOut = 0.0;
    double cppMaxOut = 0.0;
    std::size_t maxIter = 0;
};

ComparisonStats compareWaveformWithNgspice(const PreampControls& c,
                                           double peakVolts,
                                           double freqHz,
                                           double sampleRateHz,
                                           double durationSec,
                                           double ngMaxStepSec)
{
    const double dt = 1.0 / sampleRateHz;
    const auto ngRows = runNgspiceUniformTransient(c, peakVolts, freqHz, dt, durationSec, ngMaxStepSec);

    PreampStage stage;
    assert(stage.prepare(sampleRateHz, c) == SolveStatus::Ok);

    ComparisonStats stats{};
    stats.cppMinOut = stage.outputVoltage();
    stats.cppMaxOut = stage.outputVoltage();

    double sumSqErr = 0.0;
    double sumSqRef = 0.0;
    const double omega = 2.0 * std::numbers::pi * freqHz;

    assert(std::abs(stage.outputVoltage() - ngRows[0].vOut) < 1e-6);

    for (std::size_t i = 1; i < ngRows.size(); ++i) {
        const double t = static_cast<double>(i) * dt;
        assert(std::abs(ngRows[i].time - t) < 1e-11);
        const double vin = peakVolts * std::sin(omega * t);
        double vout = 0.0;
        assert(stage.processSample(vin, vout) == SolveStatus::Ok);

        const double err = std::abs(vout - ngRows[i].vOut);
        stats.maxAbsErr = std::max(stats.maxAbsErr, err);
        sumSqErr += err * err;
        sumSqRef += ngRows[i].vOut * ngRows[i].vOut;

        stats.cppMinOut = std::min(stats.cppMinOut, vout);
        stats.cppMaxOut = std::max(stats.cppMaxOut, vout);
        stats.maxIter = std::max(stats.maxIter, stage.lastIterations());
    }

    const std::size_t count = ngRows.size() - 1;
    stats.esr = (sumSqErr / static_cast<double>(count)) / ((sumSqRef / static_cast<double>(count)) + 1e-24);
    return stats;
}

double steadyStatePeak(const PreampControls& c, double peakVolts, double freqHz, double sampleRateHz)
{
    PreampStage stage;
    assert(stage.prepare(sampleRateHz, c) == SolveStatus::Ok);
    const double dt = 1.0 / sampleRateHz;
    const double omega = 2.0 * std::numbers::pi * freqHz;
    const std::size_t totalSteps = static_cast<std::size_t>(std::round((4.0 / freqHz) * sampleRateHz));
    const std::size_t measureStart = totalSteps / 2;
    double minV = 1e9;
    double maxV = -1e9;
    for (std::size_t i = 1; i <= totalSteps; ++i) {
        const double t = static_cast<double>(i) * dt;
        double vout = 0.0;
        assert(stage.processSample(peakVolts * std::sin(omega * t), vout) == SolveStatus::Ok);
        if (i >= measureStart) {
            minV = std::min(minV, vout);
            maxV = std::max(maxV, vout);
        }
    }
    return 0.5 * (maxV - minV);
}

void testDcOperatingPoint()
{
    for (bool hot : {false, true}) {
        for (bool midCut : {false, true}) {
            PreampControls c{};
            c.hot = hot;
            c.midCutEq = midCut;
            c.voicing = VoicingMode::USA;

            PreampStage stage;
            assert(stage.prepare(48000.0, c) == SolveStatus::Ok);
            const DcSnapshot ref = runNgspiceDc(c);

            const double dBp = std::abs(stage.bPlusV1Voltage() - ref.bPlusV1);
            const double d1p = std::abs(stage.v1aPlateVoltage() - ref.v1aPlate);
            const double d1k = std::abs(stage.v1aCathodeVoltage() - ref.v1aCathode);
            const double d2p = std::abs(stage.v1bPlateVoltage() - ref.v1bPlate);
            const double d2k = std::abs(stage.v1bCathodeVoltage() - ref.v1bCathode);
            const double dOa = std::abs(stage.ic1aOutputVoltage() - ref.ic1aOut);
            const double dOb = std::abs(stage.ic1bOutputVoltage() - ref.ic1bOut);
            const double dOut = std::abs(stage.outputVoltage() - ref.out);
            const double maxErr = std::max({dBp, d1p, d1k, d2p, d2k, dOa, dOb, dOut});

            std::cout << "DC [" << (hot ? "HOT" : "CLEAN") << ", " << (midCut ? "EQ" : "BYP")
                      << "] Vbp1=" << stage.bPlusV1Voltage()
                      << " V1Ap=" << stage.v1aPlateVoltage()
                      << " V1Bp=" << stage.v1bPlateVoltage()
                      << " IC1A=" << stage.ic1aOutputVoltage()
                      << " IC1B=" << stage.ic1bOutputVoltage()
                      << " max|dV|=" << maxErr << " V (iters=" << stage.lastIterations() << ")\n";

            assert(maxErr < 1e-4);
            assert(std::abs(stage.ic1aOutputVoltage() - S::kNominalPre2BiasVolts) < 1e-3);
            assert(std::abs(stage.ic1bOutputVoltage() - S::kNominalPre2BiasVolts) < 1e-3);
            assert(std::abs(stage.outputVoltage()) < 1e-6);
        }
    }

    // Live setControls + re-solve DC matches fresh ngspice DC at pot extremes.
    PreampStage stage;
    assert(stage.prepare(48000.0) == SolveStatus::Ok);
    PreampControls alt{};
    alt.gain = 1.0;
    alt.master = 1.0;
    alt.bass = 0.0;
    alt.mid = 1.0;
    alt.treble = 1.0;
    alt.tight = true;
    alt.bright = true;
    alt.hot = true;
    alt.voicing = VoicingMode::BRIT;
    alt.midCutEq = true;
    assert(stage.setControls(alt));
    assert(stage.solveDcOperatingPoint() == SolveStatus::Ok);
    const DcSnapshot ref = runNgspiceDc(alt);
    assert(std::abs(stage.v1aPlateVoltage() - ref.v1aPlate) < 1e-4);
    assert(std::abs(stage.v1bPlateVoltage() - ref.v1bPlate) < 1e-4);
    assert(std::abs(stage.ic1bOutputVoltage() - ref.ic1bOut) < 1e-4);
}

void testVoicingAndToneStackResponses()
{
    struct AcCase {
        const char* name;
        PreampControls c;
        double peakVolts;
        double freqHz;
        double sampleRateHz;
        double durationSec;
    };

    auto makeToneCfg = [](VoicingMode v, double bass, double mid, double treble) {
        PreampControls c{};
        c.gain = 0.5;
        c.master = 1.0;
        c.bass = bass;
        c.mid = mid;
        c.treble = treble;
        c.voicing = v;
        return c;
    };

    const std::vector<AcCase> cases{
        {"USA_1kHz", makeToneCfg(VoicingMode::USA, 0.5, 0.5, 0.5), 0.01, 1000.0, 240000.0, 0.003},
        {"AC_1kHz", makeToneCfg(VoicingMode::AC, 0.5, 0.5, 0.5), 0.01, 1000.0, 240000.0, 0.003},
        {"BRIT_1kHz", makeToneCfg(VoicingMode::BRIT, 0.5, 0.5, 0.5), 0.01, 1000.0, 240000.0, 0.003},
        {"USA_4kHz", makeToneCfg(VoicingMode::USA, 0.5, 0.5, 0.5), 0.01, 4000.0, 480000.0, 0.001},
        {"AC_4kHz", makeToneCfg(VoicingMode::AC, 0.5, 0.5, 0.5), 0.01, 4000.0, 480000.0, 0.001},
        {"BRIT_4kHz", makeToneCfg(VoicingMode::BRIT, 0.5, 0.5, 0.5), 0.01, 4000.0, 480000.0, 0.001},
        {"TREBLE_MAX_4kHz", makeToneCfg(VoicingMode::USA, 0.5, 0.5, 1.0), 0.01, 4000.0, 480000.0, 0.001},
        {"TREBLE_MIN_4kHz", makeToneCfg(VoicingMode::USA, 0.5, 0.5, 0.0), 0.01, 4000.0, 480000.0, 0.001},
        {"BASS_MAX_80Hz", makeToneCfg(VoicingMode::USA, 1.0, 0.5, 0.5), 0.01, 80.0, 96000.0, 0.015},
        {"BASS_MIN_80Hz", makeToneCfg(VoicingMode::USA, 0.0, 0.5, 0.5), 0.01, 80.0, 96000.0, 0.015},
        {"MID_MAX_500Hz", makeToneCfg(VoicingMode::USA, 0.5, 1.0, 0.5), 0.01, 500.0, 192000.0, 0.004},
        {"MID_MIN_500Hz", makeToneCfg(VoicingMode::USA, 0.5, 0.0, 0.5), 0.01, 500.0, 192000.0, 0.004},
    };

    for (const auto& tc : cases) {
        const double ngMaxStep = 0.5 / tc.sampleRateHz;
        const auto stats = compareWaveformWithNgspice(
            tc.c, tc.peakVolts, tc.freqHz, tc.sampleRateHz, tc.durationSec, ngMaxStep);
        std::cout << "Tone [" << tc.name << "] maxErr=" << stats.maxAbsErr << " V, esr=" << stats.esr << "\n";
        assert(stats.maxAbsErr < 2e-3);
    }

    // Physical voicing & pot direction assertions at 192 kHz.
    const double usa1k = steadyStatePeak(makeToneCfg(VoicingMode::USA, 0.5, 0.5, 0.5), 0.01, 1000.0, 192000.0);
    const double ac1k = steadyStatePeak(makeToneCfg(VoicingMode::AC, 0.5, 0.5, 0.5), 0.01, 1000.0, 192000.0);
    const double brit1k = steadyStatePeak(makeToneCfg(VoicingMode::BRIT, 0.5, 0.5, 0.5), 0.01, 1000.0, 192000.0);
    assert(brit1k > usa1k && usa1k > ac1k);

    const double trebMax = steadyStatePeak(makeToneCfg(VoicingMode::USA, 0.5, 0.5, 1.0), 0.01, 4000.0, 192000.0);
    const double trebMin = steadyStatePeak(makeToneCfg(VoicingMode::USA, 0.5, 0.5, 0.0), 0.01, 4000.0, 192000.0);
    const double bassMax = steadyStatePeak(makeToneCfg(VoicingMode::USA, 1.0, 0.5, 0.5), 0.01, 80.0, 192000.0);
    const double bassMin = steadyStatePeak(makeToneCfg(VoicingMode::USA, 0.0, 0.5, 0.5), 0.01, 80.0, 192000.0);
    const double midMax = steadyStatePeak(makeToneCfg(VoicingMode::USA, 0.5, 1.0, 0.5), 0.01, 500.0, 192000.0);
    const double midMin = steadyStatePeak(makeToneCfg(VoicingMode::USA, 0.5, 0.0, 0.5), 0.01, 500.0, 192000.0);
    assert(trebMax > 2.0 * trebMin);
    assert(bassMax > 1.5 * bassMin);
    assert(midMax > 1.2 * midMin);
}

void testSwitchesAndPre2MidCutEq()
{
    auto makeSwCfg = [](bool hot, bool tight, bool deep, bool bright, bool midCut, double gain = 0.5) {
        PreampControls c{};
        c.gain = gain;
        c.master = 0.5;
        c.hot = hot;
        c.tight = tight;
        c.deep = deep;
        c.bright = bright;
        c.midCutEq = midCut;
        return c;
    };

    struct SwCase {
        const char* name;
        PreampControls c;
        double peakVolts;
        double freqHz;
        double sampleRateHz;
        double durationSec;
    };

    const std::vector<SwCase> cases{
        {"CLEAN_1kHz", makeSwCfg(false, false, false, false, false, 1.0), 0.005, 1000.0, 240000.0, 0.003},
        {"HOT_1kHz", makeSwCfg(true, false, false, false, false, 1.0), 0.005, 1000.0, 240000.0, 0.003},
        {"TIGHT_100Hz", makeSwCfg(true, true, false, false, false, 1.0), 0.01, 100.0, 96000.0, 0.012},
        {"DEEP_OVR_100Hz", makeSwCfg(true, true, true, false, false, 1.0), 0.01, 100.0, 96000.0, 0.012},
        {"NORMAL_10kHz", makeSwCfg(true, false, false, false, false, 0.25), 0.01, 10000.0, 960000.0, 0.0004},
        {"BRIGHT_10kHz", makeSwCfg(true, false, false, true, false, 0.25), 0.01, 10000.0, 960000.0, 0.0004},
        {"PRE2_EQ_100Hz", makeSwCfg(false, false, false, false, true, 0.5), 0.005, 100.0, 96000.0, 0.012},
        {"PRE2_EQ_480Hz", makeSwCfg(false, false, false, false, true, 0.5), 0.005, 480.0, 192000.0, 0.004},
        {"PRE2_EQ_4kHz", makeSwCfg(false, false, false, false, true, 0.5), 0.005, 4000.0, 480000.0, 0.001},
    };

    for (const auto& tc : cases) {
        const double ngMaxStep = 0.5 / tc.sampleRateHz;
        const auto stats = compareWaveformWithNgspice(
            tc.c, tc.peakVolts, tc.freqHz, tc.sampleRateHz, tc.durationSec, ngMaxStep);
        std::cout << "Switch [" << tc.name << "] maxErr=" << stats.maxAbsErr << " V, esr=" << stats.esr << "\n";
        assert(stats.maxAbsErr < 2e-3);
    }

    // Dual-relay RL3+RL2 HOT boost (> +14 dB over CLEAN).
    const double clean1k = steadyStatePeak(makeSwCfg(false, false, false, false, false, 1.0), 0.002, 1000.0, 192000.0);
    const double hot1k = steadyStatePeak(makeSwCfg(true, false, false, false, false, 1.0), 0.002, 1000.0, 192000.0);
    const double hotBoostDb = 20.0 * std::log10(hot1k / clean1k);
    std::cout << "CLEAN->HOT dual-relay gain delta @ 1 kHz: +" << hotBoostDb << " dB\n";
    assert(hotBoostDb > 14.0);

    // TIGHT vs DEEP (including deep=true overriding tight=true).
    const double tight100 = steadyStatePeak(makeSwCfg(true, true, false, false, false, 1.0), 0.01, 100.0, 192000.0);
    const double deep100 = steadyStatePeak(makeSwCfg(true, false, true, false, false, 1.0), 0.01, 100.0, 192000.0);
    const double deepOvr100 = steadyStatePeak(makeSwCfg(true, true, true, false, false, 1.0), 0.01, 100.0, 192000.0);
    assert(20.0 * std::log10(tight100 / deep100) < -5.0);
    assert(std::abs(deepOvr100 - deep100) < 1e-12);

    // BRIGHT vs NORMAL @ 10 kHz.
    const double norm10k = steadyStatePeak(makeSwCfg(true, false, false, false, false, 0.25), 0.01, 10000.0, 192000.0);
    const double bright10k = steadyStatePeak(makeSwCfg(true, false, false, true, false, 0.25), 0.01, 10000.0, 192000.0);
    assert(20.0 * std::log10(bright10k / norm10k) > 6.0);

    // PRE2 bridged-T mid-cut notch around ~480 Hz vs 100 Hz / 4 kHz.
    const double eq100 = steadyStatePeak(makeSwCfg(false, false, false, false, true, 0.5), 0.005, 100.0, 192000.0);
    const double eq480 = steadyStatePeak(makeSwCfg(false, false, false, false, true, 0.5), 0.005, 480.0, 192000.0);
    const double eq4k = steadyStatePeak(makeSwCfg(false, false, false, false, true, 0.5), 0.005, 4000.0, 192000.0);
    const double byp480 = steadyStatePeak(makeSwCfg(false, false, false, false, false, 0.5), 0.005, 480.0, 192000.0);
    std::cout << "PRE2 Mid-Cut peaks: 100Hz=" << eq100 << " V, 480Hz=" << eq480
              << " V, 4kHz=" << eq4k << " V (Bypass@480Hz=" << byp480 << " V)\n";
    assert(eq480 < 0.7 * eq100 && eq480 < 0.7 * eq4k && eq480 < 0.7 * byp480);
}

void testCascadedNonlinearClippingAndZeroAlloc()
{
    static_assert(noexcept(std::declval<PreampStage&>().solveDcOperatingPoint()));
    static_assert(noexcept(std::declval<PreampStage&>().setControls(std::declval<const PreampControls&>())));
    static_assert(noexcept(std::declval<PreampStage&>().processSample(0.0, std::declval<double&>())));

    // 1.0 V peak 1 kHz in HOT mode with gain=1.0, master=1.0 drives V1A -> V1B cascaded saturation.
    {
        PreampControls c{};
        c.gain = 1.0;
        c.master = 1.0;
        c.hot = true;
        c.voicing = VoicingMode::BRIT;
        c.midCutEq = true;

        const auto stats = compareWaveformWithNgspice(c, 1.0, 1000.0, 960000.0, 0.004, 0.25e-6);
        std::cout << "Cascaded nonlinear 1.0Vpk 1kHz (HOT+BRIT+EQ): maxErr=" << stats.maxAbsErr
                  << " V, esr=" << stats.esr
                  << ", vOut=[" << stats.cppMinOut << ", " << stats.cppMaxOut << "] V"
                  << ", maxIter=" << stats.maxIter << "\n";
        assert(stats.maxAbsErr < 5e-3);
        assert(stats.esr < 1e-4);
        // Strong saturation limits output far below linear gain (~100 * 1V * EQ gain).
        assert((stats.cppMaxOut - stats.cppMinOut) < 50.0);
    }

    // Zero heap allocations across live control updates and audio-rate processing at 48 kHz.
    {
        PreampStage stage;
        assert(stage.prepare(48000.0) == SolveStatus::Ok);

#if TWEAKER40_HAS_MALLINFO2
        const auto before = mallinfo2();
#endif
        const double omega = 2.0 * std::numbers::pi * 1000.0;
        const double dt = 1.0 / 48000.0;
        for (int i = 0; i < 4096; ++i) {
            if (i == 1024) {
                PreampControls c{};
                c.gain = 0.85;
                c.master = 0.65;
                c.bass = 0.7;
                c.mid = 0.3;
                c.treble = 0.8;
                c.tight = true;
                c.bright = true;
                c.hot = true;
                c.voicing = VoicingMode::AC;
                c.midCutEq = true;
                assert(stage.setControls(c));
            } else if (i == 2048) {
                PreampControls c{};
                c.gain = 0.4;
                c.master = 0.5;
                c.voicing = VoicingMode::BRIT;
                c.midCutEq = false;
                assert(stage.setControls(c));
            }
            double y = 0.0;
            assert(stage.processSample(1.5 * std::sin(omega * (i * dt)), y) == SolveStatus::Ok);
            assert(std::isfinite(y));
        }
#if TWEAKER40_HAS_MALLINFO2
        const auto after = mallinfo2();
        assert(after.uordblks == before.uordblks && after.hblkhd == before.hblkhd);
#endif
    }
}

void testErrorContainmentAndInvalidInputs()
{
    PreampStage uninit;
    double out = 99.0;
    assert(uninit.solveDcOperatingPoint() == SolveStatus::InvalidTopology);
    assert(!uninit.setControls(PreampControls{}));
    assert(uninit.processSample(0.0, out) == SolveStatus::InvalidTopology);
    assert(out == 0.0);

    PreampStage bad;
    assert(bad.prepare(0.0) == SolveStatus::InvalidTopology);
    assert(bad.prepare(std::numeric_limits<double>::quiet_NaN()) == SolveStatus::NonFinite);
    assert(bad.prepare(48000.0, PreampControls{.gain = 1.5}) == SolveStatus::InvalidTopology);
    assert(bad.prepare(48000.0, PreampControls{.bPlusMainVolts = -5.0}) == SolveStatus::InvalidTopology);

    PreampStage stage;
    assert(stage.prepare(48000.0) == SolveStatus::Ok);
    assert(!stage.setControls(PreampControls{.master = std::numeric_limits<double>::quiet_NaN()}));
    assert(!stage.setControls(PreampControls{.bass = -0.1}));

    double y = 0.0;
    assert(stage.processSample(0.5, y) == SolveStatus::Ok);
    const double lastValidOut = y;
    const double lastValidV1bPlate = stage.v1bPlateVoltage();
    assert(std::isfinite(lastValidOut));

    assert(stage.processSample(std::numeric_limits<double>::quiet_NaN(), y) == SolveStatus::NonFinite);
    assert(y == lastValidOut);
    assert(stage.v1bPlateVoltage() == lastValidV1bPlate);

    assert(stage.processSample(std::numeric_limits<double>::infinity(), y) == SolveStatus::NonFinite);
    assert(y == lastValidOut);

    // Clean recovery on next valid sample.
    assert(stage.processSample(0.2, y) == SolveStatus::Ok);
    assert(std::isfinite(y));
}

} // namespace

int main()
{
    testDcOperatingPoint();
    testVoicingAndToneStackResponses();
    testSwitchesAndPre2MidCutEq();
    testCascadedNonlinearClippingAndZeroAlloc();
    testErrorContainmentAndInvalidInputs();
    std::cout << "All PreampStage tests passed.\n";
    return 0;
}
