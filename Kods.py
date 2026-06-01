#!/usr/bin/env python3

import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

def read(path):
	img = cv2.imread(path)

	cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
	return img

def plot(img, title, *, ref=None, save=os.getenv('SCRIPT_SAVE_IMG') is not None, show=False):
	if save:
		if ref is not None:
			print(title)
			print(f'RMSE: {rmse(img, ref):.2f}')
			print(f'SSIM: {ssim(img, ref):.2f}\n')

		cv2.cvtColor(img, cv2.COLOR_RGB2BGR, dst=img)
		cv2.imwrite(f'Figūras/{title}.jpg', img)
		return

	plt.figure()
	plt.imshow(img, cmap='grey')

	plt.title(title)
	plt.axis(False)

	if ref is not None:
		plt.figtext(0.025, 0.025, f'RMSE: {rmse(img, ref):.2f}, SSIM: {ssim(img, ref):.2f}')

	if show:
		plt.show()


def gaussian_noise(img, *, mean, std):
	noise = np.random.normal(mean, std, img.shape)

	img[:] = np.clip(img + noise, 0, 255)
	return img


def k_means(img, *, k, iter, eps=0):
	data = np.float32(img.reshape(-1, 3))

	criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, iter, eps)
	origin = cv2.KMEANS_PP_CENTERS

	_, labels, centers = cv2.kmeans(data, k, None, criteria, iter, origin)

	labels = labels.flat
	centers = np.uint8(centers)

	grey = centers[labels]
	return grey.reshape(img.shape)

def gaussian_blur(img, *, kernel):
	cv2.GaussianBlur(img, (kernel, kernel), 0, dst=img)
	return img

def log_correction(img, *, norm):
	data = np.float32(img) / 255
	data[:] = np.clip(norm * np.log(1 + data), 0, 1)

	img[:] = np.uint8(data * 255)
	return img


def improve_contrast(img, *, norm, cluster=5, blur=9, iter=10):
	clust = k_means(img, k=cluster, iter=iter)
	gaussian_blur(clust, kernel=blur)

	map = np.float32(clust) / 255
	log_correction(img, norm=1+(norm-1)*map)

	return img


def rmse(orig, modif):
	a = np.float32(orig) / 255
	b = np.float32(modif) / 255

	return np.sqrt(np.mean(np.square(a - b)))

def ssim(orig, modif):
	ssim = cv2.quality.QualitySSIM.create(orig)

	scores = ssim.compute(modif)
	channels = orig.shape[2]

	return np.mean(scores[:channels])


A = read('Bildes/Darbs.jpg')
plot(A, 'Darbs', ref=A, save=False)

B = improve_contrast(A.copy(), norm=2)
plot(B, 'Darbs - Klasterētā logaritmiskā korekcija', ref=A)

B = gaussian_noise(A.copy(), mean=0, std=32)
plot(B, 'Darbs - Trokšņains', ref=A)

C = improve_contrast(B.copy(), norm=2)
plot(C, 'Darbs - Trokšņains - Klasterētā logaritmiskā korekcija - ref=A', ref=A, save=False)
plot(C, 'Darbs - Trokšņains - Klasterētā logaritmiskā korekcija - ref=B', ref=B, show=True)


A = read('Bildes/Kaķis.jpg')
plot(A, 'Kaķis', ref=A, save=False)

B = improve_contrast(A.copy(), norm=2)
plot(B, 'Kaķis - Klasterētā logaritmiskā korekcija', ref=A)

B = gaussian_noise(A.copy(), mean=0, std=32)
plot(B, 'Kaķis - Trokšņains', ref=A)

C = improve_contrast(B.copy(), norm=2)
plot(C, 'Kaķis - Trokšņains - Klasterētā logaritmiskā korekcija - ref=A', ref=A, save=False)
plot(C, 'Kaķis - Trokšņains - Klasterētā logaritmiskā korekcija - ref=B', ref=B, show=True)


A = read('Bildes/Vilciens.jpg')
plot(A, 'Vilciens', ref=A, save=False)

B = improve_contrast(A.copy(), norm=2.5)
plot(B, 'Vilciens - Klasterētā logaritmiskā korekcija', ref=A)

B = gaussian_noise(A.copy(), mean=0, std=32)
plot(B, 'Vilciens - Trokšņains', ref=A)

C = improve_contrast(B.copy(), norm=2.5)
plot(C, 'Vilciens - Trokšņains - Klasterētā logaritmiskā korekcija - ref=A', ref=A, save=False)
plot(C, 'Vilciens - Trokšņains - Klasterētā logaritmiskā korekcija - ref=B', ref=B, show=True)


A = read('Bildes/Vīrietis.jpg')
plot(A, 'Vīrietis', ref=A, save=False)

B = improve_contrast(A.copy(), norm=2)
plot(B, 'Vīrietis - Klasterētā logaritmiskā korekcija', ref=A)

B = gaussian_noise(A.copy(), mean=0, std=32)
plot(B, 'Vīrietis - Trokšņains', ref=A)

C = improve_contrast(B.copy(), norm=2)
plot(C, 'Vīrietis - Trokšņains - Klasterētā logaritmiskā korekcija - ref=A', ref=A, save=False)
plot(C, 'Vīrietis - Trokšņains - Klasterētā logaritmiskā korekcija - ref=B', ref=B, show=True)

