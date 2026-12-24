import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
import noisereduce as nr
import soundfile as sf

# 1. LOAD AUDIO
audio_path = "Audio_Samples/my_voice.wav"
if not os.path.exists(audio_path):
    raise FileNotFoundError(f"Audio file not found: {audio_path}")
# Load as mono and resample to 24000 Hz
audio, sr = librosa.load(
    audio_path,
    sr=24000,
    mono=True
)
print("Original Audio Loaded")
print("Sampling Rate:", sr)
print("Duration:", len(audio) / sr)

# 2. NOISE REDUCTION
audio_denoised = nr.reduce_noise(
    y=audio,
    sr=sr
)
print("Noise reduction completed!")

# 3. SILENCE TRIMMING
audio_trimmed, trim_indices = librosa.effects.trim(
    audio_denoised,
    top_db=25
)
print("Silence trimming completed!")
print("Original Samples:", len(audio))
print("Trimmed Samples:", len(audio_trimmed))

# 4. NORMALIZATION
audio_normalized = librosa.util.normalize(
    audio_trimmed
)
print("Normalization completed!")

# 5. SAVE PROCESSED AUDIO
os.makedirs("Audio_Samples", exist_ok=True)
output_path = "Audio_Samples/processed_voice.wav"
sf.write(
    output_path,
    audio_normalized,
    sr
)
print("Processed audio saved at:", output_path)

# 6. COMPARE ORIGINAL AND PROCESSED AUDIO
original_time = np.arange(len(audio)) / sr
processed_time = np.arange(len(audio_normalized)) / sr
plt.figure(figsize=(14, 8))
plt.subplot(2, 1, 1)
plt.plot(original_time, audio)
plt.title("Original Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.subplot(2, 1, 2)
plt.plot(processed_time, audio_normalized)
plt.title("Processed Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/preprocessing_comparison.png")
plt.show()
print("\nAudio preprocessing completed successfully!")
