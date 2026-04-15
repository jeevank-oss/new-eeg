# -*- coding: utf-8 -*-
"""EEG signal processing utilities.

This module provides common EEG preprocessing functions for filtering,
notch removal, normalization, epoching, and feature extraction.
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch
import pywt


def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype='band')


def bandpass_filter(data, fs, lowcut=0.5, highcut=45.0, order=4, axis=-1):
    """Apply a zero-phase bandpass filter to EEG data.

    Args:
        data: ndarray, EEG signals with time samples on the last axis.
        fs: float, sampling frequency in Hz.
        lowcut: float, low cutoff frequency in Hz.
        highcut: float, high cutoff frequency in Hz.
        order: int, filter order.
        axis: int, axis corresponding to time samples.

    Returns:
        ndarray: filtered EEG signals.
    """
    data = np.asarray(data, dtype=float)
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data, axis=axis)


def notch_filter(data, fs, freq=50.0, quality=30.0, axis=-1):
    """Remove a powerline interference frequency with a notch filter."""
    data = np.asarray(data, dtype=float)
    w0 = freq / (0.5 * fs)
    b, a = iirnotch(w0, quality)
    return filtfilt(b, a, data, axis=axis)


def normalize_eeg(data, method='zscore', axis=-1, eps=1e-8):
    """Normalize EEG data channel-wise or along another axis."""
    data = np.asarray(data, dtype=float)
    if method == 'zscore':
        mean = np.mean(data, axis=axis, keepdims=True)
        std = np.std(data, axis=axis, keepdims=True)
        return (data - mean) / np.maximum(std, eps)
    if method == 'minmax':
        amin = np.min(data, axis=axis, keepdims=True)
        amax = np.max(data, axis=axis, keepdims=True)
        return (data - amin) / np.maximum(amax - amin, eps)
    raise ValueError(f"Unknown normalization method: {method}")


def epoch_signal(data, fs, epoch_seconds=1.0, overlap_seconds=0.5, axis=-1):
    """Split EEG signals into overlapping epochs."""
    data = np.asarray(data, dtype=float)
    step = int((epoch_seconds - overlap_seconds) * fs)
    length = int(epoch_seconds * fs)
    if step <= 0:
        raise ValueError('overlap_seconds must be smaller than epoch_seconds')

    axis = axis % data.ndim
    n_samples = data.shape[axis]
    if n_samples < length:
        raise ValueError('Signal length is shorter than the epoch length')

    indices = np.arange(0, n_samples - length + 1, step)
    if indices.size == 0:
        indices = np.array([0])

    shape = list(data.shape)
    shape[axis] = indices.size
    shape.insert(axis + 1, length)
    epochs = np.lib.stride_tricks.as_strided(
        data,
        shape=shape,
        strides=list(data.strides[:axis]) + [step * data.strides[axis]] + [data.strides[axis]] + list(data.strides[axis + 1:]),
        writeable=False,
    )
    return epochs


def compute_band_powers(data, fs, bands=None, axis=-1):
    """Return band power estimates for EEG data using Welch's method."""
    if bands is None:
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 45),
        }
    data = np.asarray(data, dtype=float)
    freqs, psd = welch(data, fs=fs, axis=axis, nperseg=min(256, data.shape[axis]))
    band_powers = {}
    for name, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs <= high)
        band_powers[name] = np.trapz(psd[..., mask], freqs[mask], axis=axis)
    return band_powers


def extract_wavelet_features(signal, wavelet='db4', level=5):
    """Extract wavelet decomposition features from a single EEG channel."""
    coefficients = pywt.wavedec(signal, wavelet, level=level)
    features = []
    for coeff in coefficients:
        features.append(np.mean(coeff))
        features.append(np.std(coeff))
        features.append(np.min(coeff))
        features.append(np.max(coeff))
        features.append(np.median(coeff))
    return np.array(features, dtype=float)


def preprocess_eeg(raw_eeg, fs, lowcut=0.5, highcut=45.0, notch_freq=50.0, norm_method='zscore'):
    """Full preprocessing pipeline for raw EEG data.

    Args:
        raw_eeg: ndarray, shape (n_channels, n_samples) or (..., n_samples).
        fs: float, sampling rate in Hz.
    """
    clean = bandpass_filter(raw_eeg, fs, lowcut=lowcut, highcut=highcut)
    clean = notch_filter(clean, fs, freq=notch_freq)
    clean = normalize_eeg(clean, method=norm_method)
    return clean


if __name__ == '__main__':
    import os

    fs = 256.0
    n_channels = 8
    n_samples = int(fs * 10)
    raw = np.random.randn(n_channels, n_samples)

    clean = preprocess_eeg(raw, fs)
    epochs = epoch_signal(clean, fs, epoch_seconds=2.0, overlap_seconds=1.0)
    band_powers = compute_band_powers(clean, fs)
    wavelet_feat = extract_wavelet_features(clean[0])

    print('clean shape:', clean.shape)
    print('epochs shape:', epochs.shape)
    print('band_powers:', {k: float(v) for k, v in band_powers.items()})
    print('wavelet features:', wavelet_feat.shape)
