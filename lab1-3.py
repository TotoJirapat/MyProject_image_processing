import cv2
import numpy as np

img_color = cv2.imread('ha.jpg', cv2.IMREAD_COLOR)

img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)


height = img_color.shape[0]
weight = img_color.shape[1]


canvas_width = weight*2
canvas_height = height*2


canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)



canvas[0:height,0:weight] = img_color
canvas[0:height,weight:weight*2] = img_color


cv2.imshow("Show Image", canvas)


cv2.waitKey(0)


cv2.destroyAllWindows()