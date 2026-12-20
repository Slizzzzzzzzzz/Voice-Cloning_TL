
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD AUDIO
# ==========================================

audio_path = "Audio_Samples/my_voice.wav"
audio, sr = librosa.load(audio_path, sr=None)
print("Sampling Rate:", sr)
print("Total Audio Samples:", len(audio))
print("Audio Duration:", len(audio) / sr, "seconds")


# ==========================================
# 2. PLOT AUDIO WAVEFORM
# ==========================================

time = np.arange(len(audio)) / sr
plt.figure(figsize=(14, 4))
plt.plot(time, audio)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Audio Waveform")
plt.grid()
plt.tight_layout()
plt.show()


# ==========================================
# 3. FREQUENCY ANALYSIS USING FFT
# ==========================================

# Remove DC offset
audio_clean = audio - np.mean(audio)
# Apply FFT
fft_result = np.fft.rfft(audio_clean)
# Calculate magnitude
magnitude = np.abs(fft_result) / len(audio_clean)
# Calculate frequency values
frequencies = np.fft.rfftfreq(
    len(audio_clean),
    d=1/sr
)
# Plot frequency spectrum
plt.figure(figsize=(14, 5))
plt.plot(frequencies, magnitude)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 5000)
plt.title("Frequency Spectrum of My Voice")
plt.grid()
plt.tight_layout()
plt.show()
