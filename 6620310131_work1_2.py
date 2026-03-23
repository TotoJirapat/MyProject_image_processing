import cv2
import numpy as np
import math

img = cv2.imread('church.png',cv2.IMREAD_GRAYSCALE)
height, width = img.shape
N = height * width
M = 255

histogram = [0] * 256
for i in range(height):
    for j in range(width):
        intensity = img[i, j]  
        histogram[intensity] += 1

h = [count / N for count in histogram]

c = [0] * 256
c[0] = h[0]
for i in range(1, 256):
    c[i] = c[i - 1] + h[i]


F = [math.floor(M * ci) for ci in c]

equalized_img = img.copy()
for i in range(height):
    for j in range(width):
        OG_img = img[i, j]
        equalized_img[i, j] = F[OG_img]


cv2.imshow('Original Image', img)
cv2.imshow('Equalized Image', equalized_img)
cv2.waitKey(0)
cv2.destroyAllWindows()


        