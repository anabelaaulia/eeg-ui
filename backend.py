import pandas as pd
import numpy as np
import pywt
from scipy.signal import butter, filtfilt

def bandpass_filter(data, low=1, high=45, fs=128, order=5):
    """
    Bandpass filter untuk sinyal EEG.
    Default 1–45 Hz (hilangkan DC dan noise high frequency).
    """
    nyq = 0.5 * fs
    low /= nyq
    high /= nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, data)


def load_eeg(file_source):
    """
    Load file CSV EEG (path atau file-like object).
    Handle delimiter otomatis dan skip baris error.
    """
    try:
        # Gunakan engine="python" supaya lebih fleksibel
        data = pd.read_csv(
            file_source,
            sep=None,           # autodetect delimiter (kompatibel untuk , ; \t)
            engine="python",
            on_bad_lines="skip" # skip baris yang rusak
        )
    except Exception as e:
        print("Gagal baca file:", e)
        return None, []
    
     # daftar kolom yang pasti bukan EEG
    non_eeg_cols = ["no.", "index", "time", "timestamp", "subject", "id"]
    
    # deteksi channel EEG (kolom selain time/timestamp)
    available_channels = [
        c for c in data.columns
        if c.lower() not in ["time", "timestamp", "index"]
    ]
    return data, available_channels

    # drop kolom yang tidak perlu (Index, TimeStamp kalau ada)
    drop_cols = [col for col in ["Index", "TimeStamp"] if col in data.columns]
    data = data.drop(columns=drop_cols, errors="ignore")

    # bersihkan prefix "EEG."
    data.columns = [col.replace("EEG.", "") for col in data.columns]

    # daftar channel target (10-20 system)
    channel_names = [
        'FP1', 'FP2', 'F7', 'F3', 'Fz', 'F4', 'F8',
        'T3', 'C3', 'Cz', 'C4', 'T4',
        'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2'
    ]

    # pilih kolom yang cocok
    eeg_data = data[[c for c in data.columns if c in channel_names]]

    # filter bandpass
    for ch in eeg_data.columns:
        eeg_data[ch] = bandpass_filter(eeg_data[ch].values)

    # normalisasi (z-score)
    eeg_data = (eeg_data - eeg_data.mean()) / eeg_data.std()

    # daftar channel yang tersedia
    available_channels = list(eeg_data.columns)

    return eeg_data, available_channels


def compute_average_power(eeg_data, available_channels):
    """Hitung rata-rata power tiap channel."""
    return eeg_data[available_channels].mean()


def compute_dominant_bands_wavelet(eeg_data, available_channels, wavelet="db4", level=5):
    """Cari band dominan tiap channel menggunakan DWT."""
    coeff_names = ['A5', 'D5', 'D4', 'D3', 'D2', 'D1']
    band_mapping = {
        'A5': 'Delta', 'D5': 'Theta', 'D4': 'Alpha',
        'D3': 'Beta', 'D2': 'Gamma', 'D1': 'High Gamma'
    }

    dominant_bands = {}
    for ch in available_channels:
        signal = eeg_data[ch].values
        coeffs = pywt.wavedec(signal, wavelet, level=level)
        energies = [np.sum(c**2) for c in coeffs]
        max_idx = np.argmax(energies)
        dominant_bands[ch] = band_mapping[coeff_names[max_idx]]
    return dominant_bands


def compute_dominant_bands_fft(eeg_data, available_channels, fs=250):
    """Cari band dominan tiap channel menggunakan FFT (PSD)."""
    bands = {
        "Delta": (0, 3.9),
        "Theta": (3.9, 7.8),
        "Alpha": (7.8, 15.6),
        "Beta": (15.6, 31.2),
        "Gamma": (31.2, 62.5),
        "High Gamma": (62.5, 125)
    }

    dom_bands = {}
    for ch in available_channels:
        sig = eeg_data[ch]
        freqs = np.fft.rfftfreq(len(sig), 1/fs)
        psd = np.abs(np.fft.rfft(sig))**2

        band_powers = {}
        for band_name, (fmin, fmax) in bands.items():
            mask = (freqs >= fmin) & (freqs < fmax)
            band_powers[band_name] = psd[mask].sum()

        dom_bands[ch] = max(band_powers, key=band_powers.get)

    return dom_bands


def get_channel_positions():
    """Posisi 2D channel EEG (sederhana)."""
    return {
        "FP1": (-0.5, 1.0), "FP2": (0.5, 1.0),
        "F3": (-0.5, 0.5), "F4": (0.5, 0.5),
        "C3": (-0.5, 0.0), "C4": (0.5, 0.0),
        "P3": (-0.5, -0.5), "P4": (0.5, -0.5),
        "O1": (-0.5, -1.0), "O2": (0.5, -1.0),
        "F7": (-1.0, 0.5), "F8": (1.0, 0.5),
        "T3": (-1.0, 0.0), "T4": (1.0, 0.0),
        "T5": (-1.0, -0.5), "T6": (1.0, -0.5),
        "Cz": (0, 0), "Fz": (0, 0.75), "Pz": (0, -0.75),
    }
