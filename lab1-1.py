import cv2

# โหลดภาพ
img = cv2.imread('00000_00.bmp')  # อย่าลืมใส่ path ของไฟล์ให้ถูกต้อง

# แปลงเป็น grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ใช้ adaptiveThreshold
thresh = cv2.adaptiveThreshold(gray, 255,
                               cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY, 11, 2)

# แสดงภาพ
cv2.imshow("Threshold", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()
