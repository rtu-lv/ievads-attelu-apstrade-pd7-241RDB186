#!/usr/bin/env python3

import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

def read(path):
	img = cv2.imread(path)

	cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
	return img

def plot(img, title, *, save=os.getenv('SCRIPT_SAVE_IMG') is not None, show=False):
	if save:
		cv2.cvtColor(img, cv2.COLOR_RGB2BGR, dst=img)
		cv2.imwrite(f'Figūras/{title}.jpg', img)
		return

	plt.figure()
	plt.imshow(img, cmap='grey')

	plt.title(title)
	plt.axis(False)

	if show:
		plt.show()


def salt_pepper_noise(img, *, salt, pepper):
	pixel_count = img.shape[0] * img.shape[1]

	salt_count  = math.ceil(salt * pixel_count)
	salt_coords = [np.random.randint(0, i - 1, salt_count) for i in img.shape[:2]]

	pepper_count  = math.ceil(pepper * pixel_count)
	pepper_coords = [np.random.randint(0, i - 1, pepper_count) for i in img.shape[:2]]

	img[salt_coords[0],   salt_coords[1]]   = 255
	img[pepper_coords[0], pepper_coords[1]] = 0

	return img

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


def mse(orig, modif):
	return np.mean(np.square(orig - modif))

def ssim(orig, modif):
	scores, _ = cv2.quality.QualitySSIM.compute(orig, modif)
	return sum(scores) / len(scores)

