import cv2
import numpy as np
import utlis

path = "IMG_1.1.jpg"
widthImg = 600
heightImg = 800
question = 50
choices = 4
ans = [2,1,3,2,2,3,1,2,3,4,1,4,4,1,2,2,3,4,2,3,2,1,3,4,3,3,1,4,1,4,3,1,1,2,3,3,3,3,1,1,3,4,3,1,4,2,1,1,4,1]

img = cv2.imread(path)

#กระบวนการทำภาพ
img = cv2.resize(img, (widthImg, heightImg))
imgContours = img.copy()
imgBiggestContours = img.copy()
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
imgCanny = cv2.Canny(imgBlur, 10, 70)


#การหาเส้นความชั้นความสูงทั้งหมด
countours, hierarchy = cv2.findContours(imgCanny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(imgContours, countours, -1, (0, 255, 0), 10)


#หารูปสี่เหลี่ยมผืนผ้า
rectCon = utlis.rectContour(countours)
biggestContour = utlis.getCornerPoints(rectCon[0])
id = utlis.getCornerPoints(rectCon[1])
#print(biggestContour)


if biggestContour.size != 0:
    cv2.drawContours(imgBiggestContours, biggestContour, -1, (0, 255, 0), 35)
    cv2.drawContours(imgBiggestContours, id, -1, (255, 0, 0), 35)
    
    biggestContour = utlis.reorder(biggestContour)
    ID_Student = utlis.reorder(id)
    
    pt1 = np.float32(biggestContour)
    pt2 = np.float32([[0, 0], [widthImg, 0], [0, heightImg], [widthImg, heightImg]])
    matrix = cv2.getPerspectiveTransform(pt1, pt2)
    imgWarpColored = cv2.warpPerspective(img, matrix, (widthImg, heightImg))
    
    ptG1 = np.float32(ID_Student)
    ptG2 = np.float32([[0, 0], [325, 0], [0, 150], [325, 150]])
    matrixG = cv2.getPerspectiveTransform(ptG1, ptG2)
    imgidDisplay = cv2.warpPerspective(img, matrixG, (325, 150))
    #cv2.imshow("ID", imgidDisplay)
    
    #แปลงภาพเป็นขาวดำ apply threshold
    imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
    imgThresh = cv2.threshold(imgWarpGray, 190, 255, cv2.THRESH_BINARY_INV)[1]
    
    boxes = utlis.splitBoxes(imgThresh)
    #cv2.imshow("Test", boxes[0])
    #print(cv2.countNonZero(boxes[2]))
    
    
    #พิกเซลไม่เป็นศูนย์ในแต่ละช่อง
    myPixelValues = np.zeros((question, choices))
    countC = 0
    countR = 0
    for image in boxes:
        totalPixels = cv2.countNonZero(image)
        myPixelValues[countR][countC] = totalPixels
        countC += 1
        if (countC == choices): countR += 1; countC = 0
    #print(myPixelValues)
    
    
    myIndex = []
    for x in range (0, question):
        arr = myPixelValues[x]
        myIndexVal = np.where(arr == np.amax(arr))
        myIndex.append(myIndexVal[0][0])
    print(myIndex)
    
    #การให้คะแนน
    grading = []
    for x in range (0, question):
        if ans[x] == myIndex[x]:
            grading.append(1)
        else:
            grading.append(0)
    print(grading)
    
imgBlank = np.zeros_like(img) 
imageArray = ([img, imgGray, imgBlur, imgCanny],
              [imgContours, imgBiggestContours, imgWarpColored, imgThresh])
imgStacked = utlis.stackImages(imageArray, 0.5)

cv2.imshow("Stacked Images", imgStacked)
cv2.waitKey(0)