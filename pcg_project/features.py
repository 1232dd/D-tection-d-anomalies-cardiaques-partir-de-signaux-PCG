"""Lightweight MFCC feature extraction for the PhysioNet PCG recordings."""

import wave
from pathlib import Path

import numpy as np
from scipy.fft import dct


SAMPLE_RATE = 2000
FRAME_SIZE = 100
HOP_SIZE = 50
FFT_SIZE = 256
MEL_FILTER_COUNT = 20
MFCC_COUNT = 13
FEATURE_VERSION = 2
SIGNAL_FEATURE_COUNT = 16
SIGNAL_TEMPORAL_FEATURE_COUNT = 4
_FREQUENCY_BANDS = (
    (20.0, 100.0),
    (100.0, 250.0),
    (250.0, 400.0),
    (400.0, 800.0),
)


def _hz_to_mel(frequency: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def _mel_filterbank() -> np.ndarray:
    mel_points = np.linspace(
        _hz_to_mel(np.array([20.0]))[0],
        _hz_to_mel(np.array([800.0]))[0],
        MEL_FILTER_COUNT + 2,
    )
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bins = np.floor((FFT_SIZE + 1) * hz_points / SAMPLE_RATE).astype(int)
    bins = np.clip(bins, 0, FFT_SIZE // 2)

    filters = np.zeros((MEL_FILTER_COUNT, FFT_SIZE // 2 + 1), dtype=np.float32)
    for index in range(MEL_FILTER_COUNT):
        left, center, right = bins[index : index + 3]
        if not left < center < right:
            raise ValueError("Mel filter points are not strictly increasing")
        filters[index, left:center] = (
            np.arange(left, center, dtype=np.float32) - left
        ) / (center - left)
        filters[index, center:right] = (
            right - np.arange(center, right, dtype=np.float32)
        ) / (right - center)
    return filters


_MEL_FILTERS = _mel_filterbank()
_WINDOW = np.hanning(FRAME_SIZE).astype(np.float32)


def read_pcm_recording(path: Path) -> np.ndarray:
    """Read a mono, 16-bit PCM PCG recording at the challenge sample rate."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1:
            raise ValueError(f"Expected mono audio in {path}")
        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"Expected {SAMPLE_RATE} Hz audio in {path}, "
                f"got {wav_file.getframerate()} Hz"
            )
        if wav_file.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM audio in {path}")
        if wav_file.getcomptype() != "NONE":
            raise ValueError(f"Expected uncompressed PCM audio in {path}")
        sample_count = wav_file.getnframes()
        samples = np.frombuffer(
            wav_file.readframes(sample_count), dtype="<i2"
        ).astype(np.float32)

    if samples.size != sample_count or samples.size == 0:
        raise ValueError(f"Empty or truncated PCG recording: {path}")
    return samples / 32768.0


def extract_mfcc_summary(signal: np.ndarray) -> np.ndarray:
    """Summarize MFCCs from a waveform as per-coefficient mean and stddev."""
    frames = _frame_signal(signal)
    spectrum = np.fft.rfft(frames * _WINDOW, n=FFT_SIZE, axis=1)
    power_spectrum = (np.abs(spectrum) ** 2 / FFT_SIZE).astype(np.float32)
    mel_energy = power_spectrum @ _MEL_FILTERS.T
    log_mel_energy = np.log(np.maximum(mel_energy, 1e-10))
    mfcc = dct(log_mel_energy, type=2, axis=1, norm="ortho")[:, :MFCC_COUNT]

    summary = np.concatenate(
        (
            np.mean(mfcc, axis=0, dtype=np.float64),
            np.std(mfcc, axis=0, dtype=np.float64),
        )
    )
    return summary.astype(np.float32)


def _frame_signal(signal: np.ndarray) -> np.ndarray:
    """Center a waveform and divide it into overlapping analysis frames."""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size == 0:
        raise ValueError("Cannot extract features from an empty recording")
    if not np.all(np.isfinite(signal)):
        raise ValueError("PCG recording contains non-finite samples")

    signal = signal - np.mean(signal, dtype=np.float64)
    if signal.size < FRAME_SIZE:
        signal = np.pad(signal, (0, FRAME_SIZE - signal.size))

    frame_starts = np.arange(
        0, signal.size - FRAME_SIZE + 1, HOP_SIZE, dtype=np.int64
    )
    frames = np.stack(
        [signal[start : start + FRAME_SIZE] for start in frame_starts]
    )
    return frames


def extract_signal_summary(signal: np.ndarray) -> np.ndarray:
    """Summarize frame-level amplitude and spectral statistics."""
    frames = _frame_signal(signal)
    spectrum = np.fft.rfft(frames * _WINDOW, n=FFT_SIZE, axis=1)
    power = (np.abs(spectrum) ** 2 / FFT_SIZE).astype(np.float32)
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE)

    rms = np.sqrt(np.mean(frames**2, axis=1))
    zero_crossing_rate = np.mean(
        (frames[:, 1:] * frames[:, :-1]) < 0, axis=1
    )

    analysis_band = (frequencies >= 20.0) & (frequencies < 800.0)
    band_frequencies = frequencies[analysis_band]
    band_power = power[:, analysis_band]
    total_power = np.sum(band_power, axis=1)
    safe_total = np.maximum(total_power, 1e-12)

    centroid = np.sum(band_power * band_frequencies, axis=1) / safe_total
    probabilities = band_power / safe_total[:, np.newaxis]
    spectral_entropy = -np.sum(
        probabilities * np.log(np.maximum(probabilities, 1e-12)), axis=1
    ) / np.log(band_power.shape[1])

    band_energy_ratios = []
    for low_hz, high_hz in _FREQUENCY_BANDS:
        band_mask = (frequencies >= low_hz) & (frequencies < high_hz)
        band_energy_ratios.append(
            np.sum(power[:, band_mask], axis=1) / safe_total
        )

    frame_features = np.column_stack(
        [rms, zero_crossing_rate, centroid, spectral_entropy]
        + band_energy_ratios
    )
    summary = np.concatenate(
        (
            np.mean(frame_features, axis=0, dtype=np.float64),
            np.std(frame_features, axis=0, dtype=np.float64),
        )
    )
    return summary.astype(np.float32)


def extract_recording_features(path: Path) -> np.ndarray:
    """Read a challenge WAV file and return its fixed-size MFCC summary."""
    return extract_mfcc_summary(read_pcm_recording(path))


def extract_recording_feature_sets(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read one recording and return MFCC and additional signal features."""
    signal = read_pcm_recording(path)
    return extract_mfcc_summary(signal), extract_signal_summary(signal)
