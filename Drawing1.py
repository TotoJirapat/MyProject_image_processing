import cv2

img_color = cv2.imread('leon.jpg')

img_resize = cv2.resize(img_color,(800,600))




#วาดเส้นตรง
cv2.arrowedLine(img_resize,(100,100),(500,200),(255,0,0),5)

#วาดสี่เหลี่ยม
cv2.rectangle(img_resize,(100,100),(500,500),(222,111,255),5)

#วาดวงกลม
cv2.circle(img_resize,(200,200),70,(0,0,255),7)



cv2.imshow("Original Image", img_resize)
cv2.waitKey(0)
cv2.destroyAllWindows()