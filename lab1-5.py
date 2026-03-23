import cv2

img_color = cv2.imread('ha.jpg', cv2.IMREAD_COLOR)

img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

_,img_black_white = cv2.threshold(img_gray, 120, 255, cv2.THRESH_BINARY)
   
cv2.imshow("Original Image", img_color)
cv2.imshow("B/W Image", img_black_white)

cv2.waitKey(0)

cv2.destroyAllWindows()