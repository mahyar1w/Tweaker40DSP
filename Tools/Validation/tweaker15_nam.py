"""Catalog and measure the Tweaker 15 NAM packs with upstream NAM Core's render tool."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp

from Tools.Validation.signals import load_di_wav

RATE = 48000
PACKS = {
    "USA": ("egnater-tweaker-15-usa-mode-1705", "usa", "2010s"),
    "AC": ("egnater-tweaker-15-ac-mode-1814", "ac", "2000s"),
    "BRIT": ("egnater-tweaker-15-brit-mode-1828", "br", "2010s"),
}
SWITCHES = ("power", "gain_mode", "treble_switch", "bass_switch")
CODES = ({"vi": "Vintage", "mo": "Modern"}, {"cl": "Clean", "ho": "Hot"},
         {"no": "Normal", "br": "Bright"}, {"de": "Deep", "ti": "Tight"})
FREQUENCIES = (80, 120, 180, 400, 660, 1000, 2000, 3600, 4000, 6000, 8000)


def catalog(root):
    rows = []
    for path in sorted(root.rglob("*.nam")):
        match = re.fullmatch(r"(vi|mo)(usa|ac|br)(cl|ho)(no|br)(de|ti)", path.stem.lower())
        if not match:
            raise ValueError(f"Unrecognized capture name: {path}")
        power, mode, drive, treble, bass = match.groups()
        voicing = next(v for v, (_, code, _) in PACKS.items() if code == mode)
        slug, _, era = PACKS[voicing]
        data = path.read_bytes()
        model = json.loads(data)
        metadata = model["metadata"]
        variants = {entry["max_value"]: entry["model"] for entry in model["config"]["submodels"]}
        if (model["architecture"], model["version"], model["sample_rate"]) != ("SlimmableContainer", "0.7.0", RATE):
            raise ValueError(f"Unexpected container: {path}")
        for size, weights in ((.5, 1871), (1, 12146)):
            sub = variants[size]
            if (sub["architecture"], sub["sample_rate"], len(sub["weights"])) != ("WaveNet", RATE, weights):
                raise ValueError(f"Unexpected WaveNet variant: {path}")
        if (metadata["name"] != path.stem or metadata["gear_type"] != "amp"
                or metadata["modeled_by"] != "alemarfra" or metadata["tone_type"] != era):
            raise ValueError(f"Metadata and listing disagree: {path}")
        rows.append({
            "file": path.relative_to(root).as_posix(), "voicing": voicing,
            **{key: codes[code] for key, codes, code in zip(SWITCHES, CODES, (power, drive, treble, bass))},
            "pack_url": f"https://www.tone3000.com/tones/{slug}", "listing_type": "Amp Head Capture",
            "model_id": metadata["t3k_id"], "author": metadata["modeled_by"], "era": era,
            "sample_rate": RATE, "architecture": model["architecture"], "version": model["version"],
            "full_weights": len(variants[1]["weights"]), "lite_weights": len(variants[.5]["weights"]),
            "gain_metadata": metadata["gain"], "loudness_metadata": metadata["loudness"],
            "weights_hash": metadata["weights_hash"], "file_sha256": hashlib.sha256(data).hexdigest(),
        })
    expected = set(product(PACKS, *(code.values() for code in CODES)))
    actual = {tuple(row[k] for k in ("voicing", *SWITCHES)) for row in rows}
    if actual != expected or len(rows) != len(expected) or len({r["model_id"] for r in rows}) != len(rows):
        raise ValueError("Capture matrix is incomplete or contains duplicates")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def probe_signal(di):
    t = np.arange(RATE) / RATE
    # Fixed random-free phases keep the peak of the multitone bounded.
    multitone = sum(np.sin(2*np.pi*f*t + i*i) for i, f in enumerate(FREQUENCIES))
    tone = np.sin(2*np.pi*400*t)
    sections = {
        "multitone_low": .002*multitone, "multitone_high": .035*multitone,
        "sweep": .02*chirp(t, 40, 1, 12000, method="logarithmic")*np.hanning(RATE),
        **{f"tone_{level}": level*tone for level in (.01, .05, .2, .6)},
        "recovery": tone*np.repeat([.01, .5, .01, .01], RATE//4),
        "di": di,
    }
    slices = {}
    signal = []
    at = 0
    for name, segment in sections.items():
        silence = np.zeros(RATE//4)
        signal.extend((silence, segment))
        at += len(silence)
        slices[name] = slice(at, at+len(segment))
        at += len(segment)
    return np.concatenate([*signal, np.zeros(RATE//4)]), slices


def rms(signal):
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))


def db(value):
    return float(20*np.log10(max(value, 1e-12)))


def measure(x, y, slices):
    result = {}
    for name in ("multitone_low", "multitone_high"):
        s = slices[name]
        tail = slice(s.stop-RATE//2, s.stop)
        a, b = np.fft.rfft(x[tail]), np.fft.rfft(y[tail])
        for frequency in FREQUENCIES:
            k = frequency//2
            result[f"{name}_{frequency}_db"] = db(abs(b[k])/abs(a[k]))
    for level in (.01, .05, .2, .6):
        s = slices[f"tone_{level}"]
        bins = abs(np.fft.rfft(y[s.stop-RATE//2:s.stop]))
        fundamental = bins[200]
        result[f"tone_{level}_gain_db"] = db(fundamental/(level*RATE/4))
        for harmonic in (2, 3, 4, 5):
            result[f"tone_{level}_h{harmonic}_dbc"] = db(bins[harmonic*200]/max(fundamental, 1e-12))
    recovery = y[slices["recovery"]]
    for ms in (0, 20, 50, 100, 200):
        start = RATE//2 + ms*RATE//1000
        result[f"recovery_{ms}ms_db"] = db(rms(recovery[start:start+RATE//100])/max(rms(recovery[-RATE//20:]), 1e-12))
    sweep = slices["sweep"]
    sweep = slice(sweep.start, sweep.stop + RATE//8)
    sx, sy = x[sweep], y[sweep]
    bins = np.fft.rfftfreq(len(sx), 1/RATE)
    x_spectrum = np.fft.rfft(sx)
    y_spectrum = np.fft.rfft(sy-np.mean(sy))
    for frequency in FREQUENCIES:
        band = (bins >= frequency*2**(-1/12)) & (bins <= frequency*2**(1/12))
        result[f"sweep_{frequency}_db"] = db(rms(abs(y_spectrum[band]))/max(rms(abs(x_spectrum[band])), 1e-12))
    result["sweep_rms_dbfs"] = db(rms(y[sweep]))
    di = y[slices["di"]]
    result["di_rms_dbfs"] = db(rms(di))
    result["di_peak_dbfs"] = db(np.max(abs(di)))
    di_bins = np.fft.rfftfreq(len(di), 1/RATE)
    spectrum = abs(np.fft.rfft(di-np.mean(di)))**2
    for low, high in zip((60, 120, 250, 500, 1000, 2000, 4000), (120, 250, 500, 1000, 2000, 4000, 8000)):
        energy = spectrum[(di_bins >= low) & (di_bins < high)].sum()
        result[f"di_{low}_{high}_relative_db"] = db(np.sqrt(energy/max(spectrum.sum(), 1e-20)))
    return result


def paired(rows):
    key = ("voicing", *SWITCHES)
    groups = {}
    for row in rows:
        for dimension in key:
            group = (dimension, *(row[k] for k in key if k != dimension))
            groups.setdefault(group, []).append(row)
    for group, members in groups.items():
        dimension = group[0]
        order = tuple(PACKS) if dimension == "voicing" else tuple(CODES[SWITCHES.index(dimension)].values())
        by_state = {row[dimension]: row for row in members}
        base = by_state[order[0]]
        for state in order[1:]:
            target = by_state[state]
            yield {"dimension": dimension, "from": base[dimension], "to": state,
                   **{k: (base[k] if k != dimension else "") for k in key},
                   **{k: target[k]-base[k] for k in base if k.endswith(("_db", "_dbc", "_dbfs"))}}


def measure_pair(row, x, slices, output):
    stem = Path(row["file"]).stem
    models = []
    for label in ("full", "lite"):
        path = output/f"{stem}-{label}.wav"
        rate, y = wavfile.read(path)
        if rate != RATE or y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError(f"Invalid render: {path}")
        models.append(y)
    full, lite = models
    if np.array_equal(full, lite):
        raise ValueError(f"Full and lite renders are identical: {stem}")
    section = slices["di"]
    full_di, lite_di = full[section].astype(np.float64), lite[section].astype(np.float64)
    gain = np.dot(full_di, lite_di)/max(np.dot(lite_di, lite_di), 1e-12)
    wavfile.write(output/f"{stem}-lite-di-matched.wav", RATE, (lite_di*gain).astype(np.float32))
    return {**{k: row[k] for k in ("file", "voicing", *SWITCHES)},
            **measure(x, full, slices),
            "lite_matched_di_esr": (rms(full_di-lite_di*gain)/max(rms(full_di), 1e-12))**2,
            "lite_di_level_delta_db": db(rms(lite_di)/max(rms(full_di), 1e-12))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("namModels15"))
    parser.add_argument("--catalog", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--render", type=Path)
    source.add_argument("--measure-existing", action="store_true")
    parser.add_argument("--di", type=Path, default=Path("testfile.wav"))
    parser.add_argument("--output", type=Path, default=Path("build/tweaker15-nam"))
    args = parser.parse_args()
    rows = catalog(args.models)
    write_csv(args.catalog, rows)
    if args.render is None and not args.measure_existing:
        return

    di, rate = load_di_wav(args.di)
    if rate != RATE:
        raise ValueError("Expected a 48 kHz DI")
    x, slices = probe_signal(di)
    args.output.mkdir(parents=True, exist_ok=True)
    probe_path = args.output/"probes.wav"
    if args.render is not None:
        wavfile.write(probe_path, RATE, x.astype(np.float32))
    else:
        rate, saved = wavfile.read(probe_path)
        if rate != RATE or not np.array_equal(saved, x.astype(np.float32)):
            raise ValueError("Existing renders require the original probe and DI")

    def run(row):
        if args.render is not None:
            # NAM Core uses an exclusive upper breakpoint. A width of 0.5 selects Full.
            for label, width in (("full", 1), ("lite", .25)):
                path = args.output/f"{Path(row['file']).stem}-{label}.wav"
                rendered = subprocess.run([str(args.render.resolve()), "--slim", str(width),
                                           str(args.models/row["file"]), str(probe_path), str(path)],
                                          capture_output=True, text=True)
                if rendered.returncode != 0:
                    raise RuntimeError(f"Rendering {row['file']} ({label}): {rendered.stderr}")
        return measure_pair(row, x, slices, args.output)

    with ThreadPoolExecutor(max_workers=4) as pool:
        metrics = list(pool.map(run, rows))
    write_csv(args.output/"measurements.csv", metrics)
    write_csv(args.output/"switch-deltas.csv", list(paired(metrics)))


if __name__ == "__main__":
    main()
