import cv2
import numpy as np

img = cv2.imread("00000_00.bmp", cv2.IMREAD_GRAYSCALE)

blur = cv2.GaussianBlur(img, (5, 5), 0)

threshold = np.mean(blur)

height, width = blur.shape
binary = np.zeros((height, width), dtype=np.uint8)

for i in range(height):
    for j in range(width):
        if blur[i, j] < threshold:
            binary[i, j] = 255  
        else:
            binary[i, j] = 0    

cv2.imshow("Original", img)
cv2.imshow("Manual Thresholding", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
