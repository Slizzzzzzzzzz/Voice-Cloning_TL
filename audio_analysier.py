import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# 1. LOAD AUDIO
audio_path = "Audio_Samples/my_voice.wav"
if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found: {audio_path}")
audio, sr = librosa.load(audio_path, sr=None, mono=True)
duration = len(audio) / sr
print("========== AUDIO INFORMATION ==========")
print("Sampling Rate:", sr, "Hz")
print("Total Samples:", len(audio))
print("Duration:", duration, "seconds")
print("========================================")

# Create output directory
os.makedirs("outputs", exist_ok=True)

# 2. WAVEFORM ANALYSIS
time = np.arange(len(audio)) / sr
plt.figure(figsize=(14, 4))
plt.plot(time, audio)
plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.tight_layout()
plt.savefig("outputs/waveform.png")
plt.show()

# 3. FFT FREQUENCY ANALYSIS
# Remove DC offset
audio_clean = audio - np.mean(audio)
# Perform FFT
fft_values = np.fft.rfft(audio_clean)
# Calculate magnitude
fft_magnitude = np.abs(fft_values)
# Calculate corresponding frequencies
frequencies = np.fft.rfftfreq(
    len(audio_clean),
    d=1/sr
)
plt.figure(figsize=(14, 4))
plt.plot(frequencies, fft_magnitude)
plt.title("FFT Frequency Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid()
plt.tight_layout()
plt.savefig("outputs/fft_spectrum.png")
plt.show()

# 4. STFT SPECTROGRAM

# Perform Short-Time Fourier Transform
stft = librosa.stft(
    audio,
    n_fft=2048,
    hop_length=512
)
# Calculate magnitude
stft_magnitude = np.abs(stft)
# Convert magnitude into decibels
stft_db = librosa.amplitude_to_db(
    stft_magnitude,
    ref=np.max
)
plt.figure(figsize=(14, 5))
librosa.display.specshow(
    stft_db,
    sr=sr,
    hop_length=512,
    x_axis="time",
    y_axis="hz"
)
plt.colorbar(format="%+2.0f dB")
plt.title("STFT Spectrogram")
plt.tight_layout()
plt.savefig("outputs/stft_spectrogram.png")
plt.show()

# 5. MEL-SPECTROGRAM
mel_spectrogram = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=2048,
    hop_length=512,
    n_mels=128,
    power=2.0
)
# Convert power to decibels
mel_db = librosa.power_to_db(
    mel_spectrogram,
    ref=np.max
)
plt.figure(figsize=(14, 5))
librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=512,
    x_axis="time",
    y_axis="mel"
)
plt.colorbar(format="%+2.0f dB")
plt.title("Mel-Spectrogram")
plt.tight_layout()
plt.savefig("outputs/mel_spectrogram.png")
plt.show()

print("\nAudio analysis completed successfully!")
print("All plots saved inside the outputs folder.")
