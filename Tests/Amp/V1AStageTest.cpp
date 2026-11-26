#include "../SpiceTempNetlist.h"
#include "Amp/V1AStage.h"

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

using tweaker40::amp::V1AConfig;
using tweaker40::amp::V1ASchematicValues;
using tweaker40::amp::V1AStage;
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

std::string buildCircuitBody(const V1AConfig& cfg, const std::string& vinLine)
{
    std::ostringstream oss;
    oss << std::setprecision(15);
    oss << kKorenSubckt;
    oss << "Vbp bplus_main 0 DC " << cfg.bPlusMainVolts << "\n"
        << "R43 bplus_main bplus_v1 " << V1ASchematicValues::kR43Ohms << "\n"
        << "C44 bplus_v1 0 " << V1ASchematicValues::kC44Farads << "\n"
        << "R45 bplus_v1 plate " << V1ASchematicValues::kR45Ohms << "\n"
        << "C47 bplus_v1 plate " << V1ASchematicValues::kC47Farads << "\n"
        << "C45 plate out " << V1ASchematicValues::kC45Farads << "\n"
        << "R33 out 0 " << V1ASchematicValues::kR33Ohms << "\n"
        << "R38 cathode 0 " << V1ASchematicValues::kR38Ohms << "\n"
        << "C30 cathode cathode_byp " << V1ASchematicValues::kC30Farads << "\n"
        << "R18 cathode_byp 0 "
        << (cfg.hot ? V1ASchematicValues::kR18HotClosedOhms : V1ASchematicValues::kR18CleanOhms) << "\n"
        << "R21 gain_out 0 " << V1ASchematicValues::kR21Ohms << "\n"
        << "R25 gain_out grid_mid " << V1ASchematicValues::kR25Ohms << "\n"
        << "R24 grid_mid 0 "
        << (cfg.hot ? V1ASchematicValues::kR24HotOpenOhms : V1ASchematicValues::kR24CleanOhms) << "\n"
        << "R31 grid_mid grid " << V1ASchematicValues::kR31Ohms << "\n"
        << "XV1 plate grid cathode TRIODE_12AX7_KOREN\n";

    if (cfg.includeCh1PassiveNetwork) {
        const double topOhms =
            std::max(V1ASchematicValues::kVr2MinLegOhms, (1.0 - cfg.gainWiper) * V1ASchematicValues::kVr2TotalOhms);
        const double botOhms =
            std::max(V1ASchematicValues::kVr2MinLegOhms, cfg.gainWiper * V1ASchematicValues::kVr2TotalOhms);
        oss << "C2 ch1_in tight_mid " << V1ASchematicValues::kC2Farads << "\n"
            << "C9 tight_mid tight_out " << V1ASchematicValues::kC9Farads << "\n"
            << "Rsw5 tight_mid tight_out "
            << (cfg.tight ? V1ASchematicValues::kSw5TightOpenOhms : V1ASchematicValues::kSw5DeepClosedOhms) << "\n"
            << "R12 tight_out bright_in " << V1ASchematicValues::kR12Ohms << "\n"
            << "R11 bright_in bright_sw " << V1ASchematicValues::kR11Ohms << "\n"
            << "Rsw4 bright_in bright_sw "
            << (cfg.bright ? V1ASchematicValues::kSw4BrightClosedOhms : V1ASchematicValues::kSw4NormalOpenOhms) << "\n"
            << "C12 bright_sw gain_out " << V1ASchematicValues::kC12Farads << "\n"
            << "Rvr2_top bright_in gain_out " << topOhms << "\n"
            << "Rvr2_bot gain_out 0 " << botOhms << "\n"
            << "Vin ch1_in 0 " << vinLine << "\n";
    } else {
        oss << "Vin gain_out 0 " << vinLine << "\n";
    }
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
    if (rc != 0)
        std::cerr << "ngspice failed:\n" << out << "\n";
    assert(rc == 0);
    return out;
}

struct DcSnapshot {
    double bPlusV1 = 0.0;
    double plate = 0.0;
    double cathode = 0.0;
    double grid = 0.0;
    double out = 0.0;
};

DcSnapshot runNgspiceDc(const V1AConfig& cfg)
{
    std::ostringstream oss;
    oss << "Tweaker40 V1A DC\n"
        << buildCircuitBody(cfg, "DC 0")
        << ".options reltol=1e-10 abstol=1e-14 vntol=1e-12\n"
        << ".control\n"
        << "set noaskquit\n"
        << "set numdgt=12\n"
        << "op\n"
        << "print v(bplus_v1) v(plate) v(cathode) v(grid) v(out)\n"
        << "quit\n"
        << ".endc\n"
        << ".end\n";

    const std::string text = runNgspice(oss.str());
    DcSnapshot snap{};
    bool gotBp = false, gotP = false, gotK = false, gotG = false, gotO = false;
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
        parseVal(line, "v(bplus_v1)", snap.bPlusV1, gotBp);
        parseVal(line, "v(plate)", snap.plate, gotP);
        parseVal(line, "v(cathode)", snap.cathode, gotK);
        parseVal(line, "v(grid)", snap.grid, gotG);
        parseVal(line, "v(out)", snap.out, gotO);
    }
    assert(gotBp && gotP && gotK && gotG && gotO);
    return snap;
}

struct TranRow {
    double time = 0.0;
    double vIn = 0.0;
    double vOut = 0.0;
    double vGrid = 0.0;
    double vCathode = 0.0;
    double vPlate = 0.0;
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
    return static_cast<bool>(iss >> out.time >> out.vIn >> out.vOut >> out.vGrid >> out.vCathode >> out.vPlate);
}

std::vector<TranRow> runNgspiceUniformTransient(const V1AConfig& cfg,
                                                double peakVolts,
                                                double freqHz,
                                                double dtSec,
                                                double stopSec,
                                                double maxStepSec)
{
    std::ostringstream vin;
    vin << std::setprecision(15) << "SIN(0 " << peakVolts << " " << freqHz << ")";

    const std::string inNode = cfg.includeCh1PassiveNetwork ? "v(ch1_in)" : "v(gain_out)";
    std::ostringstream oss;
    oss << std::setprecision(15)
        << "Tweaker40 V1A Transient\n"
        << buildCircuitBody(cfg, vin.str())
        << ".options reltol=1e-7 abstol=1e-12 vntol=1e-9 method=trap\n"
        << ".control\n"
        << "set noaskquit\n"
        << "set numdgt=10\n"
        << "set width=240\n"
        << "tran " << dtSec << " " << stopSec << " 0 " << maxStepSec << "\n"
        << "linearize\n"
        << "print time " << inNode << " v(out) v(grid) v(cathode) v(plate)\n"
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
    double ngMinOut = 0.0;
    double ngMaxOut = 0.0;
    double maxVgk = -1e9;
    std::size_t maxIter = 0;
};

ComparisonStats compareWaveformWithNgspice(const V1AConfig& cfg,
                                           double peakVolts,
                                           double freqHz,
                                           double sampleRateHz,
                                           double durationSec,
                                           double ngMaxStepSec)
{
    const double dt = 1.0 / sampleRateHz;
    const auto ngRows = runNgspiceUniformTransient(cfg, peakVolts, freqHz, dt, durationSec, ngMaxStepSec);

    V1AStage stage;
    assert(stage.prepare(sampleRateHz, cfg) == SolveStatus::Ok);

    ComparisonStats stats{};
    stats.cppMinOut = stage.outputVoltage();
    stats.cppMaxOut = stage.outputVoltage();
    stats.ngMinOut = ngRows[0].vOut;
    stats.ngMaxOut = ngRows[0].vOut;

    double sumSqErr = 0.0;
    double sumSqRef = 0.0;
    const double omega = 2.0 * std::numbers::pi * freqHz;

    // ngRows[0] is the t=0 DC operating point; processSample advances steps 1..N-1.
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
        stats.ngMinOut = std::min(stats.ngMinOut, ngRows[i].vOut);
        stats.ngMaxOut = std::max(stats.ngMaxOut, ngRows[i].vOut);
        stats.maxVgk = std::max(stats.maxVgk, stage.gridVoltage() - stage.cathodeVoltage());
        stats.maxIter = std::max(stats.maxIter, stage.lastIterations());
    }

    const std::size_t count = ngRows.size() - 1;
    stats.esr = (sumSqErr / static_cast<double>(count)) / ((sumSqRef / static_cast<double>(count)) + 1e-24);
    return stats;
}

double steadyStatePeakToPeak(const V1AConfig& cfg, double peakVolts, double freqHz, double sampleRateHz)
{
    V1AStage stage;
    assert(stage.prepare(sampleRateHz, cfg) == SolveStatus::Ok);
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
    return maxV - minV;
}

void testDcOperatingPoint()
{
    for (bool hot : {true, false}) {
        V1AConfig cfg{};
        cfg.hot = hot;
        cfg.includeCh1PassiveNetwork = false;

        V1AStage stage;
        assert(stage.prepare(48000.0, cfg) == SolveStatus::Ok);
        const DcSnapshot ref = runNgspiceDc(cfg);

        const double dBp = std::abs(stage.bPlusV1Voltage() - ref.bPlusV1);
        const double dP = std::abs(stage.plateVoltage() - ref.plate);
        const double dK = std::abs(stage.cathodeVoltage() - ref.cathode);
        const double dG = std::abs(stage.gridVoltage() - ref.grid);
        const double dO = std::abs(stage.outputVoltage() - ref.out);

        std::cout << "DC [" << (hot ? "HOT" : "CLEAN") << "] Vbp1=" << stage.bPlusV1Voltage()
                  << " Vp=" << stage.plateVoltage() << " Vk=" << stage.cathodeVoltage()
                  << " Vg=" << stage.gridVoltage() << " max|dV|="
                  << std::max({dBp, dP, dK, dG, dO}) << " V (iters=" << stage.lastIterations() << ")\n";

        assert(dBp < 1e-4);
        assert(dP < 1e-4);
        assert(dK < 1e-4);
        assert(dG < 1e-4);
        assert(dO < 1e-4);
    }

    // Verify CH1 passive network DC point and live switch toggling match fresh DC solve.
    V1AConfig ch1Cfg{};
    ch1Cfg.includeCh1PassiveNetwork = true;
    ch1Cfg.hot = true;
    ch1Cfg.tight = true;
    ch1Cfg.bright = true;
    ch1Cfg.gainWiper = 0.25;

    V1AStage stage;
    assert(stage.prepare(48000.0, ch1Cfg) == SolveStatus::Ok);
    DcSnapshot ref = runNgspiceDc(ch1Cfg);
    assert(std::abs(stage.plateVoltage() - ref.plate) < 1e-4);
    assert(std::abs(stage.cathodeVoltage() - ref.cathode) < 1e-4);

    assert(stage.setHot(false));
    assert(stage.setTight(false));
    assert(stage.setBright(false));
    assert(stage.setGainWiper(0.5));
    assert(stage.solveDcOperatingPoint() == SolveStatus::Ok);
    ch1Cfg.hot = false;
    ch1Cfg.tight = false;
    ch1Cfg.bright = false;
    ch1Cfg.gainWiper = 0.5;
    ref = runNgspiceDc(ch1Cfg);
    assert(std::abs(stage.plateVoltage() - ref.plate) < 1e-4);
    assert(std::abs(stage.cathodeVoltage() - ref.cathode) < 1e-4);
}

void testSmallSignalAcGainComparison()
{
    struct AcCase {
        const char* name;
        V1AConfig cfg;
        double peakVolts;
        double freqHz;
        double sampleRateHz;
        double durationSec;
    };

    const std::vector<AcCase> cases{
        // HOT vs CLEAN across 100 Hz, 1 kHz, 10 kHz
        {"HOT_100Hz", V1AConfig{.hot = true}, 0.02, 100.0, 480000.0, 0.02},
        {"CLEAN_100Hz", V1AConfig{.hot = false}, 0.02, 100.0, 480000.0, 0.02},
        {"HOT_1kHz", V1AConfig{.hot = true}, 0.02, 1000.0, 480000.0, 0.003},
        {"CLEAN_1kHz", V1AConfig{.hot = false}, 0.02, 1000.0, 480000.0, 0.003},
        {"HOT_10kHz", V1AConfig{.hot = true}, 0.02, 10000.0, 1000000.0, 0.0004},
        {"CLEAN_10kHz", V1AConfig{.hot = false}, 0.02, 10000.0, 1000000.0, 0.0004},

        // CH1 passive network: TIGHT vs DEEP (100 Hz, 1 kHz, 10 kHz)
        {"DEEP_100Hz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = false, .gainWiper = 1.0}, 0.05, 100.0, 480000.0, 0.02},
        {"TIGHT_100Hz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = true, .bright = false, .gainWiper = 1.0}, 0.05, 100.0, 480000.0, 0.02},
        {"DEEP_1kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = false, .gainWiper = 1.0}, 0.05, 1000.0, 480000.0, 0.003},
        {"TIGHT_1kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = true, .bright = false, .gainWiper = 1.0}, 0.05, 1000.0, 480000.0, 0.003},
        {"DEEP_10kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = false, .gainWiper = 1.0}, 0.05, 10000.0, 1000000.0, 0.0004},
        {"TIGHT_10kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = true, .bright = false, .gainWiper = 1.0}, 0.05, 10000.0, 1000000.0, 0.0004},

        // CH1 passive network: BRIGHT vs NORMAL at fractional gain (gainWiper = 0.25)
        {"NORMAL_100Hz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = false, .gainWiper = 0.25}, 0.05, 100.0, 480000.0, 0.02},
        {"BRIGHT_100Hz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = true, .gainWiper = 0.25}, 0.05, 100.0, 480000.0, 0.02},
        {"NORMAL_1kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = false, .gainWiper = 0.25}, 0.05, 1000.0, 480000.0, 0.003},
        {"BRIGHT_1kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = true, .gainWiper = 0.25}, 0.05, 1000.0, 480000.0, 0.003},
        {"NORMAL_10kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = false, .gainWiper = 0.25}, 0.05, 10000.0, 1000000.0, 0.0004},
        {"BRIGHT_10kHz", V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .bright = true, .gainWiper = 0.25}, 0.05, 10000.0, 1000000.0, 0.0004},
    };

    for (const auto& c : cases) {
        const auto stats = compareWaveformWithNgspice(
            c.cfg, c.peakVolts, c.freqHz, c.sampleRateHz, c.durationSec, 0.5e-6);
        std::cout << "AC [" << c.name << "] maxErr=" << stats.maxAbsErr << " V, esr=" << stats.esr
                  << ", peakOut=" << (0.5 * (stats.cppMaxOut - stats.cppMinOut)) << " V\n";
        assert(stats.maxAbsErr < 2e-3);
    }

    // Verify qualitative physical switch effects at 48 kHz / 192 kHz:
    const double hot1k = steadyStatePeakToPeak(V1AConfig{.hot = true}, 0.02, 1000.0, 192000.0);
    const double clean1k = steadyStatePeakToPeak(V1AConfig{.hot = false}, 0.02, 1000.0, 192000.0);
    const double hotBoostDb = 20.0 * std::log10(hot1k / clean1k);
    std::cout << "HOT vs CLEAN @ 1 kHz gain delta: +" << hotBoostDb << " dB\n";
    assert(hotBoostDb > 8.5 && hotBoostDb < 11.5);

    const double deep100 = steadyStatePeakToPeak(
        V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = false, .gainWiper = 1.0},
        0.05, 100.0, 192000.0);
    const double tight100 = steadyStatePeakToPeak(
        V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .tight = true, .gainWiper = 1.0},
        0.05, 100.0, 192000.0);
    const double tightCut100Db = 20.0 * std::log10(tight100 / deep100);
    std::cout << "TIGHT vs DEEP @ 100 Hz gain delta: " << tightCut100Db << " dB\n";
    assert(tightCut100Db < -5.0);

    const double normal10k = steadyStatePeakToPeak(
        V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .bright = false, .gainWiper = 0.25},
        0.05, 10000.0, 192000.0);
    const double bright10k = steadyStatePeakToPeak(
        V1AConfig{.hot = true, .includeCh1PassiveNetwork = true, .bright = true, .gainWiper = 0.25},
        0.05, 10000.0, 192000.0);
    const double brightBoost10kDb = 20.0 * std::log10(bright10k / normal10k);
    std::cout << "BRIGHT vs NORMAL @ 10 kHz (gain=0.25) delta: +" << brightBoost10kDb << " dB\n";
    assert(brightBoost10kDb > 6.0);
}

void testLargeSignalTransientAndZeroAlloc()
{
    static_assert(noexcept(std::declval<V1AStage&>().solveDcOperatingPoint()));
    static_assert(noexcept(std::declval<V1AStage&>().processSample(0.0, std::declval<double&>())));
    static_assert(noexcept(std::declval<V1AStage&>().setHot(true)));
    static_assert(noexcept(std::declval<V1AStage&>().setTight(true)));
    static_assert(noexcept(std::declval<V1AStage&>().setBright(true)));
    static_assert(noexcept(std::declval<V1AStage&>().setGainWiper(0.5)));

    // 2.5 V peak 1 kHz driving V1A into strong asymmetric triode clipping.
    {
        const V1AConfig cfg{.hot = true};
        const auto stats = compareWaveformWithNgspice(cfg, 2.5, 1000.0, 960000.0, 0.004, 0.25e-6);
        std::cout << "Large-signal 2.5V 1kHz: maxErr=" << stats.maxAbsErr << " V, esr=" << stats.esr
                  << ", vOut=[" << stats.cppMinOut << ", " << stats.cppMaxOut << "] V, maxIter=" << stats.maxIter << "\n";
        assert(stats.maxAbsErr < 5e-3);
        assert(stats.esr < 1e-4);
        // Asymmetric clipping: negative-going plate swing is much larger than positive cutoff swing.
        assert(std::abs(stats.cppMinOut) > 1.5 * std::abs(stats.cppMaxOut));
    }

    // 3.5 V peak 1 kHz pushing Vgk > +0.2 V into active positive grid conduction.
    {
        const V1AConfig cfg{.hot = true};
        const auto stats = compareWaveformWithNgspice(cfg, 3.5, 1000.0, 960000.0, 0.004, 0.25e-6);
        std::cout << "Grid-conduction 3.5V 1kHz: maxErr=" << stats.maxAbsErr << " V, esr=" << stats.esr
                  << ", maxVgk=" << stats.maxVgk << " V, maxIter=" << stats.maxIter << "\n";
        assert(stats.maxAbsErr < 5e-3);
        assert(stats.esr < 1e-4);
        assert(stats.maxVgk > 0.2);
    }

    // Zero heap allocations in processSample & live parameter switches at 48 kHz audio rate.
    {
        V1AStage stage;
        const V1AConfig cfg{.hot = true, .includeCh1PassiveNetwork = true, .gainWiper = 0.5};
        assert(stage.prepare(48000.0, cfg) == SolveStatus::Ok);

#if TWEAKER40_HAS_MALLINFO2
        const auto before = mallinfo2();
#endif
        const double omega = 2.0 * std::numbers::pi * 1000.0;
        const double dt = 1.0 / 48000.0;
        for (int i = 0; i < 4096; ++i) {
            if (i == 1024) {
                assert(stage.setHot(false));
                assert(stage.setTight(true));
                assert(stage.setBright(true));
                assert(stage.setGainWiper(0.35));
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
    V1AStage uninit;
    double out = 123.0;
    assert(uninit.solveDcOperatingPoint() == SolveStatus::InvalidTopology);
    assert(uninit.processSample(0.0, out) == SolveStatus::InvalidTopology);
    assert(out == 0.0);

    V1AStage bad;
    assert(bad.prepare(0.0) == SolveStatus::InvalidTopology);
    assert(!bad.isPrepared());
    assert(bad.prepare(std::numeric_limits<double>::quiet_NaN()) == SolveStatus::NonFinite);
    assert(bad.prepare(48000.0, V1AConfig{.gainWiper = 1.5}) == SolveStatus::InvalidTopology);
    assert(bad.prepare(48000.0, V1AConfig{.bPlusMainVolts = -10.0}) == SolveStatus::InvalidTopology);

    V1AStage stage;
    assert(stage.prepare(48000.0) == SolveStatus::Ok);
    double y = 0.0;
    assert(stage.processSample(0.5, y) == SolveStatus::Ok);
    const double lastValidOut = y;
    const double lastValidPlate = stage.plateVoltage();
    assert(std::isfinite(lastValidOut) && std::abs(lastValidOut) > 1.0);

    assert(stage.processSample(std::numeric_limits<double>::quiet_NaN(), y) == SolveStatus::NonFinite);
    assert(y == lastValidOut);
    assert(stage.plateVoltage() == lastValidPlate);

    assert(stage.processSample(std::numeric_limits<double>::infinity(), y) == SolveStatus::NonFinite);
    assert(y == lastValidOut);

    // Clean recovery on next valid sample.
    assert(stage.processSample(0.25, y) == SolveStatus::Ok);
    assert(std::isfinite(y));
}

} // namespace

int main()
{
    testDcOperatingPoint();
    testSmallSignalAcGainComparison();
    testLargeSignalTransientAndZeroAlloc();
    testErrorContainmentAndInvalidInputs();
    std::cout << "All V1AStage tests passed.\n";
    return 0;
}
