import numpy as np
import matplotlib.pyplot as plt
patient_number = '088'

LD_path = '/home/shu/zhou/new_redcnn/B30_npy_img/L067_'+ patient_number + '_input.npy'
FD_path = '/home/shu/zhou/new_redcnn/B30_npy_img/L067_'+ patient_number + '_target.npy'
image_LD = np.load(LD_path)
image_FD = np.load(FD_path)

norm_range_min = -1024.0
norm_range_max = 3072.0
image1 = image_LD * (norm_range_max - norm_range_min) + norm_range_min
image2 = image_FD * (norm_range_max - norm_range_min) + norm_range_min



fourier_transform1 = np.fft.fft2(image1)
fourier_transform2 = np.fft.fft2(image2)

fourier_shifted1 = np.fft.fftshift(fourier_transform1)
fourier_shifted2 = np.fft.fftshift(fourier_transform2)

magnitude_spectrum1 = np.abs(fourier_shifted1)
magnitude_spectrum2 = np.abs(fourier_shifted2)

plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.imshow(np.log1p(magnitude_spectrum1), cmap='gray')
plt.title('Log Magnitude Spectrum of Image 1')
plt.colorbar()

plt.subplot(2, 2, 2)
plt.imshow(np.log1p(magnitude_spectrum2), cmap='gray')
plt.title('Log Magnitude Spectrum of Image 2')
plt.colorbar()

difference_spectrum = np.abs(magnitude_spectrum1 - magnitude_spectrum2)

plt.subplot(2, 2, 3)
plt.imshow(np.log1p(difference_spectrum), cmap='gray')
plt.title('Log Difference Spectrum')
plt.colorbar()

plt.show()

low_freq_region = (slice(206, 306), slice(206, 306))
high_freq_region = (slice(None), slice(None))

mask = np.ones_like(magnitude_spectrum1, dtype=bool)
mask[low_freq_region] = False
high_freq_region = np.where(mask)

low_freq_energy1 = np.sum(magnitude_spectrum1[low_freq_region])
low_freq_energy2 = np.sum(magnitude_spectrum2[low_freq_region])

high_freq_energy1 = np.sum(magnitude_spectrum1[high_freq_region])
high_freq_energy2 = np.sum(magnitude_spectrum2[high_freq_region])

print(f"Image 1 Low Frequency Energy: {low_freq_energy1}")
print(f"Image 2 Low Frequency Energy: {low_freq_energy2}")

print(f"Image 1 High Frequency Energy: {high_freq_energy1}")
print(f"Image 2 High Frequency Energy: {high_freq_energy2}")

labels = ['Low Frequency', 'High Frequency']
image1_energies = [low_freq_energy1, high_freq_energy1]
image2_energies = [low_freq_energy2, high_freq_energy2]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots()
bars1 = ax.bar(x - width/2, image1_energies, width, label='Image 1')
bars2 = ax.bar(x + width/2, image2_energies, width, label='Image 2')

ax.set_xlabel('Frequency Region')
ax.set_ylabel('Energy')
ax.set_title('Energy Comparison between Image 1 and Image 2')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()

def autolabel(bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.0f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

autolabel(bars1)
autolabel(bars2)

plt.show()