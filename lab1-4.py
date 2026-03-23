import cv2

import numpy as np

img_color = cv2.imread('er.jpg',cv2.IMREAD_COLOR)

img_color = cv2.resize(img_color,(1000,800),None,.5,.5)

img_gray=cv2.cvtColor(img_color,cv2.COLOR_BGR2GRAY)

gray_3_channel=cv2.cvtColor(img_gray,cv2.COLOR_GRAY2BGR)
 
numpy_vertical_concat=np.concatenate((img_color,gray_3_channel),axis=0)
numpy_horizontal_concat=np.concatenate((img_color,gray_3_channel),axis=1)
 
cv2.imshow('Numpy Vertical Concat',numpy_vertical_concat)
cv2.imshow('Numpy Horizontal Concat',numpy_horizontal_concat)
 
cv2.waitKey(0)
 
cv2.destroyAllWindows()