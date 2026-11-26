#pragma once

#include "MathCoefficients.h"
#include "ToneStack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace tweaker40::math {

struct Controls {
    double gain = .5, master = .5, bass = .5, mid = .5, treble = .5;
    int voicing = 0;
    bool hot = false, tight = false, bright = false, deep = false, modern = false, midCut = false;
};

class MathAmp {
public:
    static constexpr int latencySamples = 16;

    void prepare(double rate, Controls c = {}) noexcept
    {
        prepareCalibration(rate, c, kAmp);
    }

    // Calibration supplies a single candidate parameter set to the same engine used for playback.
    void prepareCalibration(double rate, Controls c, const Coefficients& coefficients) noexcept
    {
        rate_ = std::isfinite(rate) && rate >= 8000.0 && rate <= 384000.0 ? rate : 48000.0;
        // The interpolator and decimator each delay by 32 oversampled frames.
        for (std::size_t i = 0; i < fir_.size(); ++i) {
            const double d = static_cast<double>(i) - 32.0;
            const double w = .42 - .5 * std::cos(2 * std::numbers::pi * i / 64)
                                 + .08 * std::cos(4 * std::numbers::pi * i / 64);
            fir_[i] = w * (i == 32 ? .225 : std::sin(.225 * std::numbers::pi * d) / (std::numbers::pi * d));
        }
        double sum = 0;
        for (double tap : fir_)
            sum += tap;
        for (double& tap : fir_)
            tap /= sum;
        knobStep_ = pole(16, rate_);
        fadeLength_ = std::max(1, static_cast<int>(std::round(.010 * rate_)));
        input_ = {};
        output_ = {};
        inPos_ = outPos_ = 0;
        coefficients_ = coefficients;
        knobs_ = target_ = sanitize(c);
        current_ = makeVoice(target_, coefficients_);
        toneUpdate_ = 0;
        fade_ = 0;
    }

    void setControls(Controls c) noexcept
    {
        target_ = sanitize(c);
        if (fade_ == 0 && !sameVoice(current_.controls, target_)) {
            auto transition = target_;
            transition.gain = knobs_.gain;
            transition.bass = knobs_.bass;
            transition.mid = knobs_.mid;
            transition.treble = knobs_.treble;
            transition.master = knobs_.master;
            next_ = makeVoice(transition, coefficients_);
            fade_ = fadeLength_;
        }
    }

    double process(double input) noexcept
    {
        if (!std::isfinite(input))
            input = 0;
        input = std::clamp(input, -8.0, 8.0);
        input_[inPos_] = input_[inPos_ + inputHistory] = input;
        const double* newest = &input_[inPos_ + inputHistory];
        inPos_ = (inPos_ + 1) % inputHistory;

        smooth(knobs_.gain, target_.gain);
        smooth(knobs_.master, target_.master);
        smooth(knobs_.bass, target_.bass);
        smooth(knobs_.mid, target_.mid);
        smooth(knobs_.treble, target_.treble);
        if (toneUpdate_ == 0) {
            current_.tuneDynamic(rate_ * 4, knobs_);
            if (fade_)
                next_.tuneDynamic(rate_ * 4, knobs_);
        }
        toneUpdate_ = (toneUpdate_ + 1) % 32;
        const double mix = fade_ ? 1.0 - static_cast<double>(fade_ - 1) / fadeLength_ : 0.0;
        double output = 0;
        for (std::size_t phase = 0; phase < 4; ++phase) {
            double bandLimited = 0;
            for (std::size_t k = phase; k < fir_.size(); k += 4)
                bandLimited += fir_[k] * newest[-static_cast<std::ptrdiff_t>(k / 4)];
            bandLimited *= 4;
            double y = current_.process(bandLimited, knobs_);
            if (fade_)
                y += mix * (next_.process(bandLimited, knobs_) - y);
            output_[outPos_] = output_[outPos_ + outputHistory] = y;
            if (phase == 0) {
                // Read the oldest taps before later phases advance the ring.
                const double* decimate = &output_[outPos_ + outputHistory];
                for (std::size_t k = 0; k < fir_.size(); ++k)
                    output += fir_[k] * decimate[-static_cast<std::ptrdiff_t>(k)];
            }
            outPos_ = (outPos_ + 1) % outputHistory;
        }
        if (fade_ && --fade_ == 0) {
            current_ = next_;
            setControls(target_);
        }
        return std::isfinite(output) ? output : 0.0;
    }

private:
    static constexpr std::size_t inputHistory = 17;
    static constexpr std::size_t outputHistory = 65;

    static double pole(double hz, double rate) noexcept
    {
        return -std::expm1(-2 * std::numbers::pi * std::min(hz, rate * .45) / rate);
    }

    static double clipStage(double x, double bias, double asym) noexcept
    {
        const double u = x + bias;
        const double s = u >= 0.0 ? (u / (1.0 + u * (1.0 + asym))) : (u / (1.0 - u * (1.0 - asym)));
        const double z = bias >= 0.0 ? (bias / (1.0 + bias * (1.0 + asym))) : (bias / (1.0 - bias * (1.0 - asym)));
        return s - z;
    }

    struct Biquad {
        double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
        double z1 = 0, z2 = 0;

        double process(double x) noexcept
        {
            const double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }

        void setFirstOrderBilinear(double zeroHz, double poleHz, double fs) noexcept
        {
            const double wz = 2.0 * fs * std::tan(std::numbers::pi * std::min(zeroHz, fs * 0.45) / fs);
            const double wp = 2.0 * fs * std::tan(std::numbers::pi * std::min(poleHz, fs * 0.45) / fs);
            const double k = 2.0 * fs;
            const double a0 = k + wp;
            b0 = (k + wz) / a0;
            b1 = (wz - k) / a0;
            b2 = 0.0;
            a1 = (wp - k) / a0;
            a2 = 0.0;
        }

        void setFirstOrderRational(double b0s, double b1s, double a0s, double a1s, double fs) noexcept
        {
            const double k = 2.0 * fs;
            const double den = a0s + a1s * k;
            b0 = (b0s + b1s * k) / den;
            b1 = (b0s - b1s * k) / den;
            b2 = 0.0;
            a1 = (a0s - a1s * k) / den;
            a2 = 0.0;
        }

        void setPeaking(double f0, double gainDb, double q, double fs) noexcept
        {
            const double a = std::pow(10.0, gainDb / 40.0);
            const double w0 = 2.0 * std::numbers::pi * std::min(f0, fs * 0.45) / fs;
            const double alpha = std::sin(w0) / (2.0 * q);
            const double cw = std::cos(w0);
            const double a0 = 1.0 + alpha / a;
            b0 = (1.0 + alpha * a) / a0;
            b1 = (-2.0 * cw) / a0;
            b2 = (1.0 - alpha * a) / a0;
            a1 = b1;
            a2 = (1.0 - alpha / a) / a0;
        }

        void setLowPass(double f0, double q, double fs) noexcept
        {
            const double w0 = 2.0 * std::numbers::pi * std::min(f0, fs * 0.45) / fs;
            const double alpha = std::sin(w0) / (2.0 * q);
            const double cw = std::cos(w0);
            const double a0 = 1.0 + alpha;
            b0 = (1.0 - cw) * 0.5 / a0;
            b1 = (1.0 - cw) / a0;
            b2 = b0;
            a1 = (-2.0 * cw) / a0;
            a2 = (1.0 - alpha) / a0;
        }
    };

    struct Voice {
        Controls controls;
        double preGainBase = 0, gainExp = 1, preBias = 0, preAsym = 0;
        double powerDriveBase = 0, masterExp = 1, powerBias = 0, powerAsym = 0, sag = 0, outLevel = 0;
        double interHpPole = 0, cabHpPole = 0, cabLpPole = 0, dcPole = 0, attack = 0, release = 0;
        double interHp = 0, cabHp = 0, cabLp = 0, envelope = 0, dc = 0;
        double brightGainCached = -1.0;
        Biquad tightBq{}, brightBq{};
        std::array<Biquad, 3> modernBq{};
        std::array<Biquad, 4> midCutBq{};
        std::array<Biquad, 2> cabBq{};
        ToneStack tone;

        void tuneDynamic(double rate, const Controls& c) noexcept
        {
            tone.tune(rate, controls.voicing, c.bass, c.mid, c.treble, c.master);
            if (controls.bright && std::abs(c.gain - brightGainCached) > 0.0) {
                // Schematic C12 (150 pF) across VR2 top leg relative to Bright OFF.
                constexpr double rPrev = 220e3;
                constexpr double c12 = 150e-12;
                const double rTop = std::max(1e-3, (1.0 - c.gain) * 1e6);
                const double rBotPar = controls.hot ? 4.7e6 : (1.0 / (1.0 / 4.7e6 + 1.0 / 160e3));
                const double rBot = 1.0 / (1.0 / std::max(1e-3, c.gain * 1e6) + 1.0 / rBotPar);
                const double rSum = rPrev + rTop + rBot;
                const double rPar = rPrev + rBot;
                brightBq.setFirstOrderRational(1.0, rTop * c12, 1.0, (rTop * rPar / rSum) * c12, rate);
                brightGainCached = c.gain;
            }
        }

        static double lowpass(double x, double& state, double a) noexcept
        {
            state += a * (x - state);
            return state;
        }

        double process(double x, const Controls& c) noexcept
        {
            if (controls.tight && !controls.deep)
                x = tightBq.process(x);
            if (controls.bright)
                x = brightBq.process(x);

            const double gShape = std::exp(gainExp * (c.gain - 0.5)) * (0.15 + 0.85 * c.gain) / 0.575;
            double pre = clipStage(preGainBase * gShape * x, preBias, preAsym);
            pre -= lowpass(pre, interHp, interHpPole);

            double ts = tone.process(pre);
            if (controls.midCut) {
                for (auto& bq : midCutBq)
                    ts = bq.process(ts);
            }

            const double mag = std::abs(ts);
            envelope += (mag > envelope ? attack : release) * (mag - envelope);
            const double mShape = std::exp(masterExp * (c.master - 0.5)) * (0.12 + 0.88 * c.master) / 0.56;
            const double sagScale = 1.0 / (1.0 + sag * envelope);
            double pwr = clipStage(ts * powerDriveBase * mShape * sagScale, powerBias, powerAsym)
                         * (0.40 + 1.20 * c.master);

            if (controls.modern) {
                for (auto& bq : modernBq)
                    pwr = bq.process(pwr);
            }

            pwr -= lowpass(pwr, cabHp, cabHpPole);
            pwr = lowpass(pwr, cabLp, cabLpPole);
            for (auto& bq : cabBq)
                pwr = bq.process(pwr);
            return (pwr - lowpass(pwr, dc, dcPole)) * outLevel;
        }
    };

    Voice makeVoice(Controls c, const Coefficients& f) const noexcept
    {
        const double fs = rate_ * 4;
        Voice v;
        v.controls = c;
        v.preGainBase = c.hot ? f.inGainHot : f.inGainClean;
        v.gainExp = f.gainExp;
        v.preBias = c.hot ? f.preBiasHot : f.preBiasClean;
        v.preAsym = f.preAsym;
        v.powerDriveBase = f.powerDriveBase;
        v.masterExp = f.masterExp;
        v.powerBias = f.powerBias;
        v.powerAsym = f.powerAsym;
        v.sag = f.sag * (c.modern ? .72 : 1.0);
        v.outLevel = f.outLevel;
        v.interHpPole = pole(f.preInterHP, fs);
        v.cabHpPole = pole(f.cabHP, fs);
        v.cabLpPole = pole(f.cabLP, fs);
        v.dcPole = pole(8, fs);
        v.attack = pole(32, fs);
        v.release = pole(3.5, fs);
        if (c.tight && !c.deep)
            v.tightBq.setFirstOrderBilinear(197.5, 612.5, fs);
        // Fitted to isolated switch deltas from the Tweaker 40 circuit at low drive.
        if (c.modern) {
            constexpr double lowCorner = 2 * std::numbers::pi * 250.0;
            constexpr double highCorner = 2 * std::numbers::pi * 1945.84;
            const double highGain = std::pow(10.0, 1.6874 / 20.0);
            const double level = std::pow(10.0, (1.6874 + 2.1319) / 20.0);
            v.modernBq[0].setPeaking(63.43, 3.4293, .4629, fs);
            v.modernBq[1].setFirstOrderRational(lowCorner * std::pow(10.0, -3.9861 / 20.0),
                                                1, lowCorner, 1, fs);
            v.modernBq[2].setFirstOrderRational(level * highCorner, level, highGain * highCorner, 1, fs);
        }
        if (c.midCut) {
            constexpr double corner = 2 * std::numbers::pi * 138.25;
            v.midCutBq[0].setPeaking(478.44, -4.9794, .4270, fs);
            v.midCutBq[1].setFirstOrderRational(corner * std::pow(10.0, 2.3774 / 20.0), 1, corner, 1, fs);
            v.midCutBq[2].setLowPass(9042.47, .50, fs);
            v.midCutBq[3].setPeaking(2611.49, 1.3755, .4741, fs);
        }
        v.cabBq[0].setPeaking(f.pk1Freq, f.pk1Db, f.pk1Q, fs);
        v.cabBq[1].setPeaking(f.pk2Freq, f.pk2Db, f.pk2Q, fs);
        v.tuneDynamic(fs, c);
        return v;
    }

    static Controls sanitize(Controls c) noexcept
    {
        auto unit = [](double x) { return std::isfinite(x) ? std::clamp(x, 0.0, 1.0) : .5; };
        c.gain = unit(c.gain);
        c.master = unit(c.master);
        c.bass = unit(c.bass);
        c.mid = unit(c.mid);
        c.treble = unit(c.treble);
        c.voicing = std::clamp(c.voicing, 0, 2);
        return c;
    }

    static bool sameVoice(const Controls& a, const Controls& b) noexcept
    {
        return a.voicing == b.voicing && a.hot == b.hot && a.tight == b.tight &&
               a.bright == b.bright && a.deep == b.deep && a.modern == b.modern && a.midCut == b.midCut;
    }

    void smooth(double& value, double target) const noexcept
    {
        const double delta = target - value;
        value = std::abs(delta) < 1e-7 ? target : value + knobStep_ * delta;
    }

    double rate_ = 48000, knobStep_ = 0;
    int fade_ = 0, fadeLength_ = 480;
    int toneUpdate_ = 0;
    std::size_t inPos_ = 0, outPos_ = 0;
    Coefficients coefficients_{kAmp};
    Controls knobs_{}, target_{};
    Voice current_{}, next_{};
    std::array<double, 65> fir_{};
    std::array<double, 2 * inputHistory> input_{};
    std::array<double, 2 * outputHistory> output_{};
};

} // namespace tweaker40::math
