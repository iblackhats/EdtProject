"""Read and calibrate EDF samples. No detection or PDF estimation happens here.

The EDF class checks file layout, voltage units, and EDF+D timestamps. The public
read_eeg function returns the requested electrode signals in volts and their
common sampling rate. Header patient names and dates are never displayed.
"""
import math
from pathlib import Path
import numpy as np


class EDF:
    """Read conventional little-endian, 16-bit EDF/EDF+ signal records in place."""
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:
            base = f.read(256)
            if len(base) != 256 or base[:8].strip() != b"0":
                raise ValueError("not a conventional 16-bit EDF header")
            self.discontinuous_flag = base[192:236].strip().startswith(b"EDF+D")
            self.ns = int(base[252:256])
            extra = f.read(self.ns*256)
        if len(extra) != self.ns*256:
            raise ValueError("truncated EDF header")
        self.header_bytes = int(base[184:192])
        self.record_s = float(base[244:252])
        self.records = int(base[236:244])
        pos = 0
        def take(width):
            nonlocal pos
            values = [extra[pos+i*width:pos+(i+1)*width].decode("latin-1").strip() for i in range(self.ns)]
            pos += self.ns*width
            return values
        self.labels = take(16)
        take(80)
        self.units = take(8)
        self.pmin = np.array([float(x) for x in take(8)])
        self.pmax = np.array([float(x) for x in take(8)])
        self.dmin = np.array([float(x) for x in take(8)])
        self.dmax = np.array([float(x) for x in take(8)])
        take(80)
        self.samples = np.array([int(x) for x in take(8)])
        take(32)
        self.offset = np.r_[0, np.cumsum(self.samples[:-1])]
        self.record_samples = int(self.samples.sum())
        if self.record_s <= 0 or self.record_samples <= 0:
            raise ValueError("invalid EDF record layout")
        complete = (self.path.stat().st_size-self.header_bytes)//(2*self.record_samples)
        if self.records == -1:
            self.records = complete
        if self.records > complete:
            raise ValueError("EDF shorter than declared record count")
        if self.records < 1:
            raise ValueError("no complete EDF records")

    def index(self, name):
        for i, label in enumerate(self.labels):
            normalized = label.upper().removeprefix("EEG ").removesuffix("-REF").strip()
            if normalized == name:
                return i
        raise ValueError("missing electrode " + name)

    def read(self, indices, start, length):
        first = int(start//self.record_s)
        last = int(math.ceil((start+length)/self.record_s))
        if last > self.records:
            raise ValueError("recording shorter than the requested interval")
        # EDF+D may contain gaps. Verify the annotation timeline from the first
        # record through the requested end before using a contiguous prefix.
        read_first = 0 if self.discontinuous_flag else first
        with self.path.open("rb") as f:
            f.seek(self.header_bytes+read_first*2*self.record_samples)
            raw = f.read((last-read_first)*2*self.record_samples)
        records = np.frombuffer(raw, dtype="<i2").reshape(last-read_first, self.record_samples)
        if self.discontinuous_flag:
            annotation_indices = [i for i,label in enumerate(self.labels) if "ANNOT" in label.upper()]
            if not annotation_indices:
                raise ValueError("EDF+D has no timekeeping annotation channel")
            i = annotation_indices[0]
            annotation = records[:, self.offset[i]:self.offset[i]+self.samples[i]]
            try:
                onsets = np.array([float(row.tobytes().split(b"\x14")[0].split(b"\x15")[0]) for row in annotation])
            except ValueError as exc:
                raise ValueError("cannot parse EDF+D timekeeping annotations") from exc
            expected = np.arange(last)*self.record_s
            if not np.allclose(onsets-onsets[0],expected,rtol=0,atol=1e-6):
                raise ValueError("EDF+D has a gap before the requested analysis endpoint")
            records = records[first:]
        output = {}
        for name, i in indices.items():
            rate = self.samples[i]/self.record_s
            values = records[:, self.offset[i]:self.offset[i]+self.samples[i]].reshape(-1).astype(float)
            scale = self.dmax[i]-self.dmin[i]
            if scale <= 0:
                raise ValueError("invalid digital calibration")
            values = (values-self.dmin[i])*(self.pmax[i]-self.pmin[i])/scale+self.pmin[i]
            unit = self.units[i].lower().replace("\u00b5", "u").replace("\u03bc", "u")
            factor = {"v": 1, "mv": 1e-3, "uv": 1e-6, "nv": 1e-9}.get(unit)
            if factor is None:
                raise ValueError("unrecognized EEG physical unit " + repr(self.units[i]))
            begin = int(round((start-first*self.record_s)*rate))
            need = int(round(length*rate))
            values = values[begin:begin+need]*factor
            if len(values) != need or not np.all(np.isfinite(values)):
                raise ValueError("invalid physical EEG samples")
            output[name] = (values, rate)
        return output


def read_eeg(file_path, electrode_names, start_seconds, duration_seconds):
    """Return ({electrode: voltage_array}, sampling_rate_in_Hz)."""
    edf = EDF(file_path)
    selected = {name: edf.index(name) for name in electrode_names}
    data = edf.read(selected, start_seconds, duration_seconds)
    rates = {rate for values, rate in data.values()}
    if len(rates) != 1:
        raise ValueError("selected electrodes have different sampling rates")
    sampling_rate = rates.pop()
    if sampling_rate < 100 or not sampling_rate.is_integer():
        raise ValueError("this notebook needs an integer sampling rate of at least 100 Hz")
    return {name: values for name, (values, rate) in data.items()}, int(sampling_rate)
