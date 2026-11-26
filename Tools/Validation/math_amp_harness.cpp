#include "Amp/Tweaker40Amp.h"
#include "Math/MathAmp.h"

#include <algorithm>
#include <cstddef>

using tweaker40::math::Controls;
using tweaker40::math::MathAmp;

namespace {
Controls controls(int mode, const double* pots, unsigned switches)
{
    return {pots[0], pots[1], pots[2], pots[3], pots[4], mode / 2, bool(mode % 2),
            bool(switches & 1), bool(switches & 2), bool(switches & 4), bool(switches & 8), bool(switches & 16)};
}
}

extern "C" __attribute__((visibility("default"))) void render_math(const double* in, double* out, std::size_t n, int mode,
                            const double* pots, unsigned switches, const double* p)
{
    MathAmp amp;
    const auto c = controls(mode, pots, switches);
    if (p)
        amp.prepareCalibration(48000, c, {
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10],
            p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18], p[19], p[20]
        });
    else
        amp.prepare(48000, c);
    for (std::size_t i = 0; i < n; ++i)
        out[i] = amp.process(in[i]);
}

extern "C" __attribute__((visibility("default"))) int render_circuit_scaled(
    const double* in, double* out, std::size_t n, int mode, const double* pots, unsigned switches,
    double inputScale, double outputScale)
{
    namespace a = tweaker40::amp;
    using tweaker40::circuit::SolveStatus;
    const auto c = controls(mode, pots, switches);
    auto cfg = a::Tweaker40AmpControls::withNominalPluginCalibration();
    cfg.inputScaleVolts *= inputScale;
    cfg.outputScale *= outputScale;
    cfg.preamp.gain = c.gain;
    cfg.preamp.master = c.master;
    cfg.preamp.bass = c.bass;
    cfg.preamp.mid = c.mid;
    cfg.preamp.treble = c.treble;
    cfg.preamp.voicing = static_cast<a::VoicingMode>(c.voicing);
    cfg.preamp.hot = c.hot;
    cfg.preamp.tight = c.tight;
    cfg.preamp.bright = c.bright;
    cfg.preamp.deep = c.deep;
    cfg.preamp.midCutEq = c.midCut;
    cfg.powerAmp.mode = c.modern ? a::PowerMode::Modern : a::PowerMode::Vintage;
    a::Tweaker40Amp amp;
    if (amp.prepare(48000, cfg) != SolveStatus::Ok)
        return -1;
    int failures = 0;
    for (std::size_t i = 0; i < n; ++i)
        failures += amp.processSample(in[i], out[i]) != SolveStatus::Ok;
    return failures;
}

extern "C" __attribute__((visibility("default"))) int render_circuit(
    const double* in, double* out, std::size_t n, int mode, const double* pots, unsigned switches)
{
    return render_circuit_scaled(in, out, n, mode, pots, switches, 1.0, 1.0);
}
