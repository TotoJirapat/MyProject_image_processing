#6620310131 
import cv2
import numpy as np

image = cv2.imread("segment-1.png", cv2.IMREAD_GRAYSCALE)
img = cv2.resize(image, (300, 300))

median_blurred = cv2.medianBlur(img, 3)
gaussian_blurred = cv2.GaussianBlur(median_blurred, (5, 5), 0)

binary = cv2.adaptiveThreshold(gaussian_blurred, 255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV, 11, 2)

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=4)

print(f"จำนวนของวัตถุทั้งหมด: {num_labels - 1}")

min_area = 30
count = 0
for i in range(1, num_labels):  
    area = stats[i, cv2.CC_STAT_AREA]
    if area >= min_area:
        count += 1

print(f"จำนวนเม็ดยา: {count}")

cv2.imshow("Original (Resized)", img)
cv2.imshow("Binary Image", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
