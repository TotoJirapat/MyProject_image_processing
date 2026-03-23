import cv2

img_color = cv2.imread('ha.jpg', cv2.IMREAD_COLOR)

img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)

cv2.imshow("Original Image", img_color)
cv2.imshow("Gray Image", img_gray)

cv2.waitKey(0)

cv2.destroyAllWindows