#pragma once

#include "Amp/ToneStackValues.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tweaker40::math {

// Bilinear state-space transfer for PRE1 D7–D8, driven at TS_IN.
// The reference inverse applies only the change from the fitted center response.
class ToneStack {
public:
    void tune(double rate, int voicing, double bass, double mid, double treble, double master) noexcept
    {
        const std::array settings{bass, mid, treble, master};
        const auto sameSettings = [](const std::array<double, 4>& a, const std::array<double, 4>& b) noexcept {
            return std::abs(a[0] - b[0]) <= 0.0 && std::abs(a[1] - b[1]) <= 0.0 &&
                   std::abs(a[2] - b[2]) <= 0.0 && std::abs(a[3] - b[3]) <= 0.0;
        };
        const bool topologyChanged = std::abs(rate - rate_) > 0.0 || voicing != voicing_;
        if (!topologyChanged && sameSettings(settings, settings_))
            return;
        if (topologyChanged) {
            reference_ = {};
            adjusted_ = {};
            rate_ = rate;
            voicing_ = voicing;
        }
        // Keep reference fixed to USA at noon so AC and BRIT retain their schematic voicing curves.
        if (topologyChanged || std::abs(master - settings_[3]) > 0.0)
            reference_.design(rate, 0, .5, .5, .5, master);
        adjusted_.design(rate, voicing, bass, mid, treble, master);
        settings_ = settings;
        centered_ = (voicing == 0) && sameSettings(settings, {0.5, 0.5, 0.5, master});
    }

    double process(double x) noexcept
    {
        const double referenceState = reference_.outputState();
        const double input = (x - referenceState) / reference_.direct;
        reference_.advance(input);
        if (centered_) {
            adjusted_.state = reference_.state;
            return x;
        }
        const double y = adjusted_.direct * input + adjusted_.outputState();
        adjusted_.advance(input);
        if (std::isfinite(y))
            return y;
        reference_.state = adjusted_.state = {};
        return 0;
    }

private:
    struct Transfer {
        using Values = amp::ToneStackValues;
        using State = std::array<double, 4>;
        std::array<State, 4> transition{};
        State input{}, output{}, state{};
        double direct = 1;

        double outputState() const noexcept { return dot(output, state); }

        void advance(double x) noexcept
        {
            State next{};
            for (std::size_t i = 0; i < next.size(); ++i)
                next[i] = dot(transition[i], state) + input[i] * x;
            state = next;
        }

        static double dot(const State& a, const State& b) noexcept
        {
            return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
        }

        void design(double rate, int voicing, double bass, double mid, double treble, double master) noexcept
        {
            enum Node : std::size_t { slope, low, middle, high, wiper, ac, source, ground };
            // Solve once for the input column and each capacitor memory column.
            constexpr std::size_t nodes = source;
            std::array<std::array<double, nodes + 5>, nodes> matrix{};
            const auto stamp = [&](Node pos, Node neg, double conductance, std::size_t memory = 4) {
                for (const auto node : {pos, neg}) {
                    if (node >= source)
                        continue;
                    const auto other = node == pos ? neg : pos;
                    matrix[node][node] += conductance;
                    if (other < source)
                        matrix[node][other] -= conductance;
                    if (other == source)
                        matrix[node][nodes] += conductance;
                    if (memory < 4)
                        matrix[node][nodes + 1 + memory] += node == pos ? conductance : -conductance;
                }
            };
            const auto pot = [](double fraction, double resistance) {
                return std::max(Values::kPotMinLegOhms, fraction * resistance);
            };
            const bool isAC = voicing == 1;
            const bool isBrit = voicing == 2;
            const double masterBottom = pot(master, Values::kVr7MasterTotalOhms);
            const double masterLoad = pot(1 - master, Values::kVr7MasterTotalOhms)
                                    + 1.0 / (1.0 / masterBottom + 1.0 / Values::kR3Ohms
                                             + 1.0 / Values::kDefaultLoadOhms);
            stamp(source, slope, 1.0 / (Values::kR2Ohms + (isBrit ? 0.0 : Values::kR10Ohms)));
            stamp(high, wiper, 1.0 / pot(1 - treble, Values::kVr5TrebleTotalOhms));
            stamp(wiper, low, 1.0 / pot(treble, Values::kVr5TrebleTotalOhms));
            stamp(low, middle, 1.0 / pot(bass, Values::kVr3BassTotalOhms));
            stamp(middle, ground, 1.0 / pot(mid, Values::kVr4MidTotalOhms));
            stamp(wiper, ground, 1.0 / masterLoad);

            constexpr double c10 = Values::kC10Farads;
            constexpr double c5 = Values::kC5Farads;
            constexpr double c11 = Values::kC11Farads;
            constexpr double series = c10 * c5 / (c10 + c5);
            constexpr double parallel = c10 * (c5 + c11) / (c10 + c5 + c11);
            // AC admittance is s*C_series plus the admittance of a series RC leg.
            constexpr double acTime = Values::kR9Ohms * c11 * (c10 + c5) / (c10 + c5 + c11);
            constexpr std::array positive{source, slope, slope, source};
            constexpr std::array negative{high, low, middle, ac};
            const State capacitance{isBrit ? c10 : isAC ? series : parallel,
                                     Values::kC3Farads, Values::kC4Farads, parallel - series};
            const std::size_t capacitors = isAC ? 4 : 3;
            for (std::size_t i = 0; i < capacitors; ++i)
                stamp(positive[i], negative[i], 2 * rate * capacitance[i], i);
            if (isAC)
                stamp(ac, high, (parallel - series) / acTime);
            else
                stamp(ac, ground, 1);

            // The conductance matrix is symmetric positive definite.
            for (std::size_t k = 0; k < nodes; ++k) {
                for (std::size_t i = k + 1; i < nodes; ++i) {
                    const double factor = matrix[i][k] / matrix[k][k];
                    for (std::size_t j = k + 1; j < matrix[k].size(); ++j)
                        matrix[i][j] -= factor * matrix[k][j];
                }
            }
            for (std::size_t i = nodes; i-- > 0;) {
                for (std::size_t j = nodes; j < matrix[i].size(); ++j) {
                    for (std::size_t k = i + 1; k < nodes; ++k)
                        matrix[i][j] -= matrix[i][k] * matrix[k][j];
                    matrix[i][j] /= matrix[i][i];
                }
            }

            direct = matrix[wiper][nodes];
            for (std::size_t i = 0; i < capacitors; ++i) {
                input[i] = 0;
                output[i] = matrix[wiper][nodes + 1 + i];
                for (std::size_t j = 0; j < capacitors; ++j) {
                    const std::size_t col = nodes + 1 + j;
                    const double pos = positive[i] == source ? 0.0 : matrix[positive[i]][col];
                    transition[i][j] = 2 * (pos - matrix[negative[i]][col]) - (i == j);
                    // Divide out the common DC zero before inverting the reference.
                    // Capacitor voltages at DC are all 1 for a unit input, so B' = -A * ones.
                    input[i] -= transition[i][j];
                }
            }
        }
    };

    Transfer reference_{}, adjusted_{};
    std::array<double, 4> settings_{};
    double rate_ = 0;
    int voicing_ = -1;
    bool centered_ = true;
};

} // namespace tweaker40::math
