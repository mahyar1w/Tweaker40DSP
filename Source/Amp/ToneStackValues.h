#pragma once

namespace tweaker40::amp {

struct ToneStackValues {
    // Tone stack & SW6 USA/AC/BRIT (PRE1 D7-C8)
    static constexpr double kR10Ohms = 56e3;
    static constexpr double kR2Ohms = 33e3;
    static constexpr double kC10Farads = 470e-12;
    static constexpr double kC5Farads = 180e-12;
    static constexpr double kC11Farads = 560e-12;
    static constexpr double kR9Ohms = 10e6;
    static constexpr double kC3Farads = 0.022e-6;
    static constexpr double kC4Farads = 0.018e-6;
    static constexpr double kVr5TrebleTotalOhms = 250e3; // B250K linear
    static constexpr double kVr3BassTotalOhms = 1e6;      // 05A1M (electrical wiper ratio)
    static constexpr double kVr4MidTotalOhms = 25e3;      // B25K linear

    // Master volume (PRE1 VR7 05A1M + R3)
    static constexpr double kVr7MasterTotalOhms = 1e6;
    static constexpr double kR3Ohms = 1e6;
    static constexpr double kDefaultLoadOhms = 1e6;
    static constexpr double kPotMinLegOhms = 1e-3;
};

} // namespace tweaker40::amp
