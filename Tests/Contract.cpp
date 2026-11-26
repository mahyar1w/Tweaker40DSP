#include "Circuit/Interface.h"

#include <array>
#include <cassert>

using tweaker40::circuit::NonlinearStamp;

static bool resistor(void* context, std::span<const double> x,
                     std::span<double> f, std::span<double> j) noexcept
{
    if (x.size() != 1 || f.size() != 1 || j.size() != 1)
        return false;
    const auto conductance = *static_cast<const double*>(context);
    f[0] += conductance * x[0];
    j[0] += conductance;
    return true;
}

int main()
{
    double conductance = 0.001;
    NonlinearStamp stamp{&conductance, resistor};
    const std::array<double, 1> x{2.0};
    std::array<double, 1> f{};
    std::array<double, 1> j{};
    assert(stamp.evaluate(stamp.context, x, f, j));
    assert(f[0] == 0.002 && j[0] == 0.001);
    assert(!stamp.evaluate(stamp.context, x, f, std::span<double>{}));
}
