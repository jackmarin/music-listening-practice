"""Extract musically meaningful features from a recorded clip with librosa,
and turn them into a short plain-language description for the LLM prompt.

Optionally, if the `panns_inference` package is installed (pip install
panns-inference torch), a pretrained AudioSet tagging model (PANNs CNN14) is
used for a rough instrumentation/timbre guess, filtered to labels relevant to
Western art music. Without it, a lighter heuristic guess is used instead.
"""

import numpy as np
import librosa

SR = 22050

# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# AudioSet labels worth reporting for an orchestral / early-music context
_RELEVANT_TAGS = {
    "Choir", "Opera", "A capella", "Chant", "Mantra", "Singing",
    "Male singing", "Female singing", "Child singing", "Yodeling",
    "Orchestra", "Musical ensemble", "Chamber music",
    "Violin, fiddle", "Cello", "Double bass", "Viola", "Bowed string instrument",
    "Pizzicato", "String section", "Plucked string instrument",
    "Harp", "Harpsichord", "Guitar", "Mandolin", "Lute",
    "Piano", "Electric piano", "Organ", "Hammond organ",
    "Flute", "Clarinet", "Oboe", "Bassoon", "Saxophone",
    "Trumpet", "Trombone", "French horn", "Brass instrument", "Tuba",
    "Timpani", "Drum", "Snare drum", "Percussion", "Cymbal", "Wood block",
    "Bell", "Church bell", "Glockenspiel", "Marimba, xylophone",
    "Synthesizer", "Electronic music", "Theremin", "Sampler",
    "Classical music", "Music of the Middle Ages", "Baroque music",
    "Rapping", "Hip hop music", "Beatboxing",
}

_panns_model = None  # lazy-loaded singleton


def _try_panns(y):
    """Return list of (label, prob) from PANNs AudioSet tagging, or None."""
    global _panns_model
    try:
        from panns_inference import AudioTagging, labels
    except ImportError:
        return None
    try:
        if _panns_model is None:
            _panns_model = AudioTagging(checkpoint_path=None, device="cpu")
        y32 = librosa.resample(y, orig_sr=SR, target_sr=32000)
        clipwise, _ = _panns_model.inference(y32[None, :])
        probs = clipwise[0]
        pairs = [
            (labels[i], float(probs[i]))
            for i in np.argsort(probs)[::-1][:40]
            if labels[i] in _RELEVANT_TAGS and probs[i] > 0.05
        ]
        return pairs[:8] or None
    except Exception:
        return None


def _estimate_key(chroma_mean):
    best = (None, -2.0)
    for i in range(12):
        rolled = np.roll(chroma_mean, -i)
        for profile, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            r = np.corrcoef(rolled, profile)[0, 1]
            if r > best[1]:
                best = (f"{_PITCHES[i]} {mode}", r)
    return best  # (key_name, confidence)


def extract_features(wav_path):
    """Return (features_dict, plain_language_description)."""
    y, _ = librosa.load(wav_path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    duration = len(y) / SR
    if duration < 1.0:
        raise ValueError("Recording too short after trimming silence (< 1s). Record a longer clip.")

    f = {"duration_sec": round(duration, 1)}

    # --- rhythm ---
    tempo, beats = librosa.beat.beat_track(y=y, sr=SR)
    tempo = float(np.atleast_1d(tempo)[0])
    onset_env = librosa.onset.onset_strength(y=y, sr=SR)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SR)
    onset_rate = len(onsets) / duration
    # pulse clarity: how strongly a steady beat stands out
    pulse = librosa.beat.plp(onset_envelope=onset_env, sr=SR)
    pulse_clarity = float(np.mean(pulse > 0.5 * pulse.max())) if pulse.max() > 0 else 0.0
    f.update(tempo_bpm=round(tempo), onset_rate_per_sec=round(onset_rate, 2),
             pulse_clarity=round(pulse_clarity, 2))

    # --- harmony / key ---
    y_harm, y_perc = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=SR)
    chroma_mean = chroma.mean(axis=1)
    key, key_conf = _estimate_key(chroma_mean)
    # Aggregate pitch-class coverage over the WHOLE clip. NOTE: a wandering
    # single-line melody also covers many pitch classes over time, so this
    # measures melodic range/chromaticism, NOT how many voices sound at once.
    chroma_norm = chroma_mean / (chroma_mean.sum() + 1e-9)
    chroma_entropy = float(-np.sum(chroma_norm * np.log2(chroma_norm + 1e-9)))  # max ~3.58

    # PER-FRAME simultaneity — the real texture signal. For each frame, how
    # concentrated is the pitch content right now? Monophony: one dominant
    # pitch class (+ harmonic leakage) per frame -> low frame entropy and few
    # strong chroma bins. Polyphony: several independent pitches per frame.
    col = chroma / (chroma.sum(axis=0, keepdims=True) + 1e-9)
    frame_entropy = -np.sum(col * np.log2(col + 1e-9), axis=0)
    frame_entropy_med = float(np.median(frame_entropy))
    # median count of chroma bins carrying >25% of the frame's peak energy
    strong_bins = (chroma > 0.25 * chroma.max(axis=0, keepdims=True)).sum(axis=0)
    strong_bins_med = float(np.median(strong_bins))
    f.update(estimated_key=key, key_confidence=round(float(key_conf), 2),
             pitch_class_coverage_over_time=round(chroma_entropy, 2),
             simultaneous_pitch_entropy=round(frame_entropy_med, 2),
             simultaneous_strong_pitches=round(strong_bins_med, 1))

    # --- texture density ---
    harm_energy = float(np.mean(y_harm**2))
    perc_energy = float(np.mean(y_perc**2))
    perc_ratio = perc_energy / (harm_energy + perc_energy + 1e-12)
    contrast = librosa.feature.spectral_contrast(y=y, sr=SR)
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=SR)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=SR)))
    rms = librosa.feature.rms(y=y)[0]
    dyn_range_db = float(20 * np.log10((rms.max() + 1e-9) / (np.percentile(rms, 10) + 1e-9)))
    f.update(percussive_energy_ratio=round(perc_ratio, 2),
             spectral_contrast_mean=round(float(np.mean(contrast)), 1),
             spectral_flatness=round(flatness, 4),
             spectral_centroid_hz=round(centroid),
             spectral_rolloff_hz=round(rolloff),
             dynamic_range_db=round(dyn_range_db, 1))

    # --- instrumentation ---
    panns_tags = _try_panns(y)
    if panns_tags:
        f["pretrained_instrument_tags"] = [
            f"{label} ({prob:.2f})" for label, prob in panns_tags
        ]

    return f, describe(f)


def describe(f):
    """Convert the raw feature dict into a short plain-language paragraph."""
    parts = []
    parts.append(f"Clip is about {f['duration_sec']}s long.")

    # rhythm
    if f["tempo_bpm"] < 30 or (f["pulse_clarity"] < 0.15 and f["onset_rate_per_sec"] < 2):
        parts.append("There is little or no steady beat — the rhythm feels free "
                     "and floating (chant-like or unmetered).")
    else:
        strength = "strong, clear" if f["pulse_clarity"] > 0.4 else "moderate"
        parts.append(f"Detected tempo is roughly {f['tempo_bpm']} BPM with a "
                     f"{strength} pulse.")
    parts.append(f"Note-onset density is about {f['onset_rate_per_sec']} attacks "
                 f"per second ({'busy/active' if f['onset_rate_per_sec'] > 4 else 'sparse/sustained' if f['onset_rate_per_sec'] < 1.5 else 'moderate'} surface activity).")

    # harmony
    if f["estimated_key"]:
        conf = "confident" if f["key_confidence"] > 0.7 else "tentative"
        parts.append(f"Estimated key: {f['estimated_key']} ({conf} estimate, "
                     f"r={f['key_confidence']}).")
    # texture: judge simultaneity from PER-FRAME measures, not the aggregate
    spe, ssp = f["simultaneous_pitch_entropy"], f["simultaneous_strong_pitches"]
    if spe < 1.6 and ssp <= 2:
        parts.append("Frame-by-frame, only ONE pitch (plus its harmonics) tends "
                     "to sound at a time — strong evidence of a SINGLE melodic "
                     "line (monophonic texture), even if the melody covers many "
                     "notes over the clip.")
    elif spe < 2.0 and ssp <= 2.5:
        parts.append(f"Frame-by-frame, roughly {ssp:.0f}–{ssp+1:.0f} pitches sound "
                     "simultaneously — thin texture: a melody with light "
                     "accompaniment/drone, or two-voice polyphony.")
    else:
        parts.append(f"Frame-by-frame, several pitches ({ssp:.0f}+) sound "
                     "simultaneously — genuinely multi-voice texture (full "
                     "chords or several independent lines).")
    cov = f["pitch_class_coverage_over_time"]
    parts.append(f"Across the whole clip the melody/harmony visits "
                 f"{'few pitch classes (narrow, modal, or drone-like)' if cov < 2.4 else 'many pitch classes (wide-ranging or chromatic)' if cov > 3.2 else 'a moderate range of pitch classes'} "
                 "— note this reflects motion over TIME and does not by itself "
                 "imply multiple voices.")

    # texture / timbre
    if f["percussive_energy_ratio"] > 0.35:
        parts.append("Significant percussive/transient energy (drums, plucked "
                     "attacks, or hard consonants).")
    elif f["percussive_energy_ratio"] < 0.1:
        parts.append("Almost entirely sustained/harmonic energy — smooth, "
                     "sustained texture (voices, bowed strings, or organ-like).")
    bright = ("bright/trebly" if f["spectral_centroid_hz"] > 2500
              else "dark/mellow" if f["spectral_centroid_hz"] < 1200 else "balanced")
    parts.append(f"Overall timbre is {bright} (spectral centroid ≈ "
                 f"{f['spectral_centroid_hz']} Hz).")
    if f["dynamic_range_db"] > 25:
        parts.append("Wide dynamic range (big contrasts between loud and soft).")
    elif f["dynamic_range_db"] < 10:
        parts.append("Narrow dynamic range (fairly constant loudness).")

    # pretrained classifier
    if "pretrained_instrument_tags" in f:
        parts.append("A pretrained audio classifier (PANNs/AudioSet) tags the "
                     "clip as: " + ", ".join(f["pretrained_instrument_tags"]) + ".")
    else:
        parts.append("(No pretrained instrument classifier available — "
                     "instrumentation must be inferred from the timbral stats "
                     "above. Note these are recorded through a laptop mic from "
                     "another device's speaker, so treat them as rough.)")

    return " ".join(parts)


if __name__ == "__main__":
    import sys, json
    feats, desc = extract_features(sys.argv[1])
    print(json.dumps(feats, indent=2))
    print()
    print(desc)
