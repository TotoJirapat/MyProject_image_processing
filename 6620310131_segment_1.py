import cv2
import numpy as np

img = cv2.imread('00000_00.bmp', 1)
img = cv2.resize(img, (300, 300))  

hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
total_pixels = img.size

th_old = np.mean(img)

while True:
  
    lower = np.arange(0, int(th_old))
    upper = np.arange(int(th_old), 256)

    
    weight1 = np.sum(hist[lower])
    weight2 = np.sum(hist[upper])

  
    if weight1 == 0 or weight2 == 0:
        break
    m1 = np.sum(lower * hist[lower]) / weight1
    m2 = np.sum(upper * hist[upper]) / weight2

   
    th_new = (m1 + m2) / 2

   
    if abs(th_new - th_old) < 0.5:
        break
    th_old = th_new

final_threshold = int(th_new)

_, result =cv2.threshold(img, final_threshold, 255, cv2.THRESH_BINARY)


cv2.imshow("Original", img)
cv2.imshow("Segmented by Histogram Thresholding", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
