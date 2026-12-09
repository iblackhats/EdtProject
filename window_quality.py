"""Technical checks used to compare EEG windows; no class labels are used.

Only conventional EDF files with one-second records are supported here. That
layout was checked in all 200 supplied files. EEG voltages and detector features
are read separately by eeg_reader.py.
"""
import csv
from pathlib import Path
import numpy as np
from eeg_reader import EDF


def quality_flags(path, electrodes, search_seconds):
    """Return flat/clipped channel-seconds and a contiguous-prefix length.

    Flat means all stored samples in that channel-second are exactly equal.
    Clipped means at least one sample reaches/exceeds an EDF digital limit.
    These conservative flags are technical screening, not artifact diagnosis.
    """
    edf = EDF(path)
    if edf.record_s != 1:
        raise ValueError("selection requires one-second EDF records")
    selected = [edf.index(name) for name in electrodes]
    rates = edf.samples[selected]
    if len(set(rates)) != 1 or rates[0] < 100:
        raise ValueError("EEG channels must share a sampling rate of at least 100 Hz")
    if np.any(edf.dmax[selected] <= edf.dmin[selected]):
        raise ValueError("invalid digital limits")
    if np.any(edf.pmax[selected] <= edf.pmin[selected]):
        raise ValueError("invalid voltage calibration")
    count = min(int(search_seconds), edf.records)
    with edf.path.open("rb") as file:
        file.seek(edf.header_bytes)
        raw = file.read(count * 2 * edf.record_samples)
    records = np.frombuffer(raw, dtype="<i2").reshape(count, edf.record_samples)
    flat = np.zeros((count, len(electrodes)), dtype=bool)
    clipped = np.zeros_like(flat)
    minimum = np.zeros_like(flat, dtype=int)
    maximum = np.zeros_like(flat, dtype=int)
    for column, index in enumerate(selected):
        signal = records[:, edf.offset[index]:edf.offset[index] + edf.samples[index]]
        minimum[:, column] = signal.min(axis=1)
        maximum[:, column] = signal.max(axis=1)
        flat[:, column] = maximum[:, column] == minimum[:, column]
        clipped[:, column] = np.any(
            (signal <= edf.dmin[index]) | (signal >= edf.dmax[index]), axis=1)

    prefix = count
    if edf.discontinuous_flag:
        annotation = next((i for i, label in enumerate(edf.labels)
                           if "ANNOT" in label.upper()), None)
        if annotation is None:
            raise ValueError("EDF+D has no timekeeping annotation channel")
        samples = records[:, edf.offset[annotation]:edf.offset[annotation] + edf.samples[annotation]]
        onsets = np.array([float(row.tobytes().split(b"\x14")[0].split(b"\x15")[0])
                           for row in samples])
        if not np.all(np.isfinite(onsets)):
            raise ValueError("invalid EDF+D record timestamps")
        mismatch = np.flatnonzero(np.abs(onsets - onsets[0] - np.arange(count)) > 1e-6)
        if len(mismatch):
            prefix = int(mismatch[0])
    return flat, clipped, prefix, minimum, maximum


def choose_window(path, electrodes, starts, duration):
    """Choose the fewest flagged channel-seconds, breaking ties by earliest start.

    Scan only through max(starts)+duration. Windows beyond the first EDF+D gap
    are not considered. No clips from different times are joined together.
    """
    starts = list(starts)
    if duration <= 0 or not starts or min(starts) < 0:
        raise ValueError("invalid candidate intervals")
    if any(int(start) != start for start in starts) or int(duration) != duration:
        raise ValueError("use whole seconds for selection")
    flat, clipped, prefix, minimum, maximum = quality_flags(path, electrodes, max(starts) + duration)
    candidates = []
    for start in starts:
        end = start + duration
        if end > prefix:
            continue
        f, c = flat[start:end], clipped[start:end]
        constant = minimum[start:end].min(axis=0) == maximum[start:end].max(axis=0)
        # One unit = one electrode during one second. Do not double-count flags.
        candidates.append({"start_seconds": start, "end_seconds": end,
                           "flagged_channel_seconds": int(np.count_nonzero(f | c)),
                           "flat_channel_seconds": int(f.sum()),
                           "clipped_channel_seconds": int(c.sum()),
                           "constant_channels": " ".join(name for name, flag in zip(electrodes, constant) if flag)})
    if not candidates:
        return {"status": "excluded", "reason": "no candidate contains a full contiguous window",
                "continuous_prefix_seconds": prefix, "valid_candidates": 0}
    usable = [item for item in candidates if not item["constant_channels"]]
    best = min(usable or candidates, key=lambda item: (item["flagged_channel_seconds"], item["start_seconds"]))
    earliest = min(candidates, key=lambda item: item["start_seconds"])
    status = "excluded" if not usable else "review" if best["flagged_channel_seconds"] else "pass"
    reason = "a requested channel is constant in every candidate window" if not usable else "technical flags remain" if status == "review" else ""
    best.update({"status": status, "reason": reason,
                 "flagged_percent": 100 * best["flagged_channel_seconds"] / (duration * len(electrodes)),
                 "earliest_flagged_channel_seconds": earliest["flagged_channel_seconds"],
                 "continuous_prefix_seconds": prefix, "valid_candidates": len(usable)})
    return best


def save_intervals(rows, path):
    """Export anonymous interval choices; never export source names or PHI."""
    fields = ["record_id", "manifest_row", "status", "start_seconds", "end_seconds",
              "flagged_channel_seconds", "flagged_percent", "flat_channel_seconds",
              "clipped_channel_seconds", "earliest_flagged_channel_seconds",
              "valid_candidates", "continuous_prefix_seconds", "constant_channels", "reason"]
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
