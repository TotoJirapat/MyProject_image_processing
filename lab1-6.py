import cv2

img = cv2.imread('ha.jpg', cv2.IMREAD_COLOR) 

for x in range(img.shape[1]):  
    img[100, x] = (0, 0, 255)  

img[200, :] = (0,255, 0)

img[:, 150] = (255, 0, 0)

cv2.imshow('My image', img)

cv2.waitKey(0)

cv2.destroyAllWindows()