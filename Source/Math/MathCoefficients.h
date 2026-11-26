#pragma once

namespace tweaker40::math {

// Unified Tweaker 40 behavioral amp + shared capture-chain contour parameters.
// All six voicings/modes share this single parameter set; differences come strictly
// from the schematic ToneStack (USA/AC/BRIT), Clean/Hot preamp trim, switches, and knobs.
struct Coefficients {
    double inGainClean;
    double inGainHot;
    double gainExp;
    double preBiasClean;
    double preBiasHot;
    double preAsym;
    double preInterHP;
    double powerDriveBase;
    double masterExp;
    double powerBias;
    double powerAsym;
    double sag;
    double outLevel;
    double cabHP;
    double cabLP;
    double pk1Freq;
    double pk1Db;
    double pk1Q;
    double pk2Freq;
    double pk2Db;
    double pk2Q;
};

inline constexpr Coefficients kAmp{
    0.95,        // inGainClean
    9.047871,    // inGainHot
    1.483286,    // gainExp
    0.07784,     // preBiasClean
    0.005886,    // preBiasHot
    -0.292811,   // preAsym
    146.345103,  // preInterHP
    9.432434,    // powerDriveBase
    2.174655,    // masterExp
    0.23234,     // powerBias
    -0.365182,   // powerAsym
    0.16933,     // sag
    0.254323,    // outLevel
    76.181229,   // cabHP
    9135.374917, // cabLP
    3429.950069, // pk1Freq
    7.932517,    // pk1Db
    0.5483,      // pk1Q
    564.286003,  // pk2Freq
    -3.378105,   // pk2Db
    0.912664     // pk2Q
};

} // namespace tweaker40::math
