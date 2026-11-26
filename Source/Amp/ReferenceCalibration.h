#pragma once

#include <array>

namespace tweaker40::amp {

// Input and output multipliers relative to nominal plugin calibration.
inline constexpr std::array<std::array<double, 2>, 6> kReferenceCalibration{{
    {0.5, 19.9206354683},
    {2.8, 0.650069026266},
    {2.8, 5.31360309364},
    {1.4, 1.05371624832},
    {2.8, 4.74228270255},
    {1.4, 1.39036739541},
}};

} // namespace tweaker40::amp
