#include "Amp/Tweaker40Amp.h"
#include "Math/MathAmp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <vector>

namespace {

using tweaker40::math::Controls;
using tweaker40::circuit::SolveStatus;

void check(bool ok)
{
    if (!ok)
        std::abort();
}

struct Circuit {
    tweaker40::amp::Tweaker40Amp amp;

    static auto mapped(Controls c)
    {
        auto cfg = tweaker40::amp::Tweaker40AmpControls::withNominalPluginCalibration();
        cfg.preamp.voicing = tweaker40::amp::VoicingMode::BRIT;
        cfg.preamp.hot = true;
        cfg.preamp.gain = c.gain;
        cfg.preamp.master = c.master;
        cfg.preamp.bass = c.bass;
        cfg.preamp.mid = c.mid;
        cfg.preamp.treble = c.treble;
        cfg.preamp.midCutEq = c.midCut;
        cfg.powerAmp.mode = tweaker40::amp::PowerMode::Modern;
        return cfg;
    }

    void prepare(int fs, Controls c) { check(amp.prepare(fs, mapped(c)) == SolveStatus::Ok); }
    void setControls(Controls c)
    {
        auto cfg = mapped(c);
        cfg.fxLoop.bPlusPiVolts = amp.powerAmp().bPlusPiVolts();
        check(amp.setControls(cfg));
    }
    double process(double x)
    {
        double y = 0;
        check(amp.processSample(x, y) == SolveStatus::Ok);
        return y;
    }
};

template <class Engine>
void run(int pass, const char* name, int fs, int bs, bool automation)
{
    const int count = fs / (automation ? 2 : 20);
    std::vector<double> input(count), output(count);
    for (int i = 0; i < count; ++i) {
        const auto t = 2 * std::numbers::pi * i / fs;
        input[i] = .85 * (.55 * std::sin(110*t) + .30 * std::sin(220*t) + .15 * std::sin(329.63*t));
    }
    Controls cfg;
    cfg.voicing = 2;
    cfg.hot = cfg.modern = cfg.midCut = true;
    cfg.gain = .75;
    cfg.master = .65;
    Engine amp;
    amp.prepare(fs, cfg);
    for (int i = 0; i < 64; ++i)
        (void)amp.process(input[i]);

    using Clock = std::chrono::steady_clock;
    double elapsed = 0, peakLoad = 0;
    int misses = 0;
    for (int offset = 0; offset < count; offset += bs) {
        const auto n = std::min(bs, count - offset);
        if (automation) {
            const auto p = 2 * std::numbers::pi * offset / count;
            cfg.gain = .45 + .45 * std::sin(p);
            cfg.treble = .35 + .35 * std::cos(p);
            cfg.mid = .40 + .30 * std::sin(2*p);
            cfg.master = .55 + .25 * std::cos(p);
        }
        const auto start = Clock::now();
        amp.setControls(cfg);
        for (int i = 0; i < n; ++i)
            output[offset+i] = amp.process(input[offset+i]);
        const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
        elapsed += seconds;
        const double load = seconds * fs / n;
        peakLoad = std::max(peakLoad, load);
        misses += load > 1;
    }
    for (const auto y : output)
        check(std::isfinite(y));
    std::printf("%d,%s,%d,%d,%d,%.8f,%.6f,%d\n", pass, name, fs, bs, automation, elapsed*1000, peakLoad, misses);
}

} // namespace

int main()
{
    std::puts("pass,engine,rate,block,automation,ms,peak_load,misses");
    for (int pass = 1; pass <= 5; ++pass) {
        const auto pair = [&](int fs, int bs, bool automation) {
            if (pass % 2)
                run<Circuit>(pass, "circuit", fs, bs, automation);
            run<tweaker40::math::MathAmp>(pass, "math", fs, bs, automation);
            if (!(pass % 2))
                run<Circuit>(pass, "circuit", fs, bs, automation);
        };
        for (int fs : {44100, 48000, 96000})
            for (int bs : {32, 64, 128, 256, 512})
                pair(fs, bs, false);
        pair(48000, 128, true);
    }
}
