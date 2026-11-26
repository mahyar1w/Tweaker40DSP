# Tweaker40DSP

Virtual-analog C++20 / JUCE 8 guitar amplifier simulation modeled after the **Egnater Tweaker 40** head. No neural network inference runs in the DSP engine.

The project builds two independent plugin variants (`VST3`, `Standalone`, and macOS `AU`) sharing the same twelve front-panel and rear-panel controls:

| Plugin Target | Plugin Code | Engine | Characteristics |
| --- | --- | --- | --- |
| **`Tweaker40DSP`** (`Tweaker 40`) | `Tw40` | Direct Modified Nodal Analysis (MNA) circuit solver | Full nonlinear nodal simulation of Koren 12AX7 triodes (`V1A`, `V1B`, `V3`, `V4`), Koren 6L6GC push-pull power pentodes, NE5532 op-amp stages, passive `USA`/`AC`/`BRIT` tone stack, switched `PRE2` bridged-T mid-cut notch, tube/op-amp FX loop, 3-node B+ supply sag, output transformer, and `Vintage`/`Modern` negative feedback using Woodbury rank-r Newton-Raphson solves. |
| **`Tweaker40Math`** (`Tweaker 40 Math`) | `TwMt` | 4× oversampled behavioral + schematic EQ model | Rational saturation stages, envelope tracking, and a bilinear state-space passive tone stack derived directly from the schematic (`~60×` lower CPU load than full MNA, `16` host samples of FIR resampling latency). |

> **Speaker cabinet note:** `Tweaker40DSP` models the amplifier head into an 8 Ω load without a speaker cabinet IR. Pair it with an external cabinet impulse-response loader for direct recording unless evaluating head-level output.

---

## Controls

Both plugins expose the same automatable parameter layout and seven factory presets:

- **Continuous controls**: `Gain`, `Bass`, `Mid`, `Treble`, `Master`
- **Voicing & channel switches**:
  - `Voicing`: `USA` / `AC` / `BRIT` (`SW6` tone-stack topology & slope network)
  - `Channel Mode`: `Clean` / `Hot` (`RL3` / `RL2` gain & cathode bypass)
  - `Tight` & `Bright` (`SW5` low-cut & `SW4` bright cap across `Gain`)
  - `Deep` (low-end voicing)
  - `Power Mode`: `Vintage` / `Modern` (`POWER RL2` negative-feedback contour)
  - `Mid Cut`: independent `PRE2 RL1` active bridged-T ~450 Hz mid scoop
  - `FX Loop`: `Bypass` / `Active` (`Inst` / `Line`)

---

## Prerequisites

- **Build toolchain**: CMake `>= 3.22`, Ninja (or Make), and a C++20 compiler (`GCC >= 12`, `Clang >= 15`, or AppleClang).
- **JUCE 8**: Located automatically via `find_package(JUCE 8)`, a local checkout passed via `-DTWEAKER40_JUCE_SOURCE_DIR=/path/to/JUCE`, or fetched automatically from GitHub (`8.0.4`) via CMake `FetchContent`.
- **Linux system libraries** (for `-DTWEAKER40_BUILD_PLUGIN=ON`):
  - Arch Linux:
    ```bash
    sudo pacman -S --needed base-devel git cmake ninja pkgconf \
      alsa-lib jack2 freetype2 fontconfig libx11 libxext libxrandr \
      libxinerama libxcursor libxcomposite mesa libglvnd
    ```
  - Ubuntu / Debian:
    ```bash
    sudo apt-get install -y build-essential git cmake ninja-build pkg-config \
      libasound2-dev libfreetype6-dev libfontconfig1-dev libx11-dev libxext-dev \
      libxrandr-dev libxinerama-dev libxcursor-dev libxcomposite-dev libgl1-mesa-dev
    ```
- **Offline verification (optional, required for CTest SPICE comparisons & Python reference tests)**:
  - `ngspice` on `PATH`
  - Python `>= 3.10` with `numpy` and `pytest`

---

## Building

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTWEAKER40_BUILD_PLUGIN=ON
cmake --build build -j
```

To use an existing local JUCE 8 source checkout instead of fetching over the network:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTWEAKER40_BUILD_PLUGIN=ON \
  -DTWEAKER40_JUCE_SOURCE_DIR=/path/to/JUCE
cmake --build build -j
```

Built plugin bundles and standalone executables are written under:
- `build/Source/Plugin/Tweaker40DSP_artefacts/Release/` (`VST3/`, `Standalone/`, and `AU/` on macOS)
- `build/Source/Plugin/Tweaker40Math_artefacts/Release/` (`VST3/`, `Standalone/`, and `AU/` on macOS)

To build only the JUCE-free C++20 circuit/math libraries, unit tests, and benchmarks:

```bash
cmake -S . -B build-core -G Ninja -DCMAKE_BUILD_TYPE=Release -DTWEAKER40_BUILD_PLUGIN=OFF
cmake --build build-core -j
```

---

## Testing & Validation

Run the C++ unit, plugin, and `ngspice` parity suite:

```bash
ctest --test-dir build --output-on-failure
```

Validate the schematic JSON transcriptions and reference SPICE decks:

```bash
python3 CircuitData/validate_circuit.py
```

Run the offline Python SPICE & real-time safety reference suite:

```bash
PYTHONPATH=. pytest Tests/Reference
```

Run the real-time callback benchmark diagnostic (`Tweaker40DSP` circuit engine vs sample-rate block budgets):

```bash
PYTHONPATH=. python3 -m Tools.Validation.verify_gate6 --report-only
```

*(Note: Full-circuit MNA solves in `Tweaker40DSP` are CPU-intensive and target 44.1/48 kHz on desktop CPUs; `Tweaker40Math` runs >60× faster and comfortably clears 44.1–96 kHz real-time block budgets.)*

---

## Repository Structure

- [`Source/Circuit/`](Source/Circuit/) — JUCE-free Modified Nodal Analysis solver (`LinearMna.h` with Woodbury rank-r specialization) and smooth nonlinear device models (`Triode12AX7.h`, `Pentode6L6.h`, `OpAmpNE5532.h`).
- [`Source/Amp/`](Source/Amp/) — Schematic-derived amplifier stages (`V1AStage.h`, `PreampStage.h`, `FxLoopStage.h`, `PowerAmpStage.h`, `Tweaker40Amp.h`, `ToneStackValues.h`, `ReferenceCalibration.h`).
- [`Source/Math/`](Source/Math/) — 4× oversampled `Tweaker40Math` engine and bilinear schematic tone stack (`MathAmp.h`, `ToneStack.h`, `MathCoefficients.h`).
- [`Source/DSP/`](Source/DSP/) — Lock-free audio-thread safety and overrun telemetry (`RealtimeSafetyMonitor.h`).
- [`Source/Plugin/`](Source/Plugin/) & [`Source/UI/`](Source/UI/) — JUCE 8 processor, parameter/preset mapping, and custom editor.
- [`CircuitData/`](CircuitData/) — Machine-validated schematic netlist transcriptions (`*.json`) and reference `ngspice` decks (`CircuitData/Spice/*.cir`).
- [`Tests/`](Tests/) & [`Benchmarks/`](Benchmarks/) — C++20 unit/SPICE/plugin tests, Python `ngspice` validation tests, and real-time benchmarks.
- [`Tools/Validation/`](Tools/Validation/) — Offline `ngspice` comparison harnesses and model calibration scripts.

---

## License & Disclaimer

- This repository's source code is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`) — see [LICENSE](LICENSE).
- **JUCE 8 licensing note:** When building and distributing `Tweaker40DSP` or `Tweaker40Math` binaries linked against JUCE 8 without a commercial JUCE license, JUCE 8's open-source **GNU Affero General Public License v3.0 (`AGPL-3.0`)** terms apply to the combined work (compatible with `GPL-3.0-or-later` under GPLv3 Section 13).
- **Trademark disclaimer:** "Egnater" and "Tweaker" are trademarks of their respective owners. This project is an independent circuit simulation and is not affiliated with, endorsed by, or sponsored by Egnater Amplification.
