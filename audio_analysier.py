import librosa
import numpy as np
import matplotlib.pyplot as plt


audio_path = "Audio_Samples/my_voice.wav"
audio, sr = librosa.load(audio_path, sr=None)

print("Sampling Rate:", sr)
print("Total Audio Samples:", len(audio))
print("Audio Duration:", len(audio) / sr, "seconds")

time = np.arange(len(audio)) / sr
plt.figure(figsize=(14, 4))
plt.plot(time, audio)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Audio Waveform")
plt.grid()
plt.show()

