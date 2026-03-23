import cv2
import numpy as np
import math

def deskew_with_hough(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # หาเส้นตรง
    lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
    if lines is None:
        print("ไม่เจอเส้นสำหรับปรับเอียง")
        return img

    angles = []

    for rho, theta in lines[:,0]:
        # หามุมจากเส้น
        angle_deg = (theta * 180 / np.pi) - 90
        # เอามุมเฉพาะเส้นเกือบตั้งตรง
        if -45 < angle_deg < 45:
            angles.append(angle_deg)

    if len(angles) == 0:
        print("ไม่พบมุมที่ใช้ได้")
        return img

    # ค่าเฉลี่ยมุม
    median_angle = np.median(angles)
    print("มุมเอียงที่ตรวจพบ:", median_angle)

    # ใช้ sin cos tan (แค่สาธิตการคำนวณ)
    rad = np.deg2rad(median_angle)
    sin_val = math.sin(rad)
    cos_val = math.cos(rad)
    tan_val = math.tan(rad)
    print(f"sin={sin_val:.3f}, cos={cos_val:.3f}, tan={tan_val:.3f}")

    # หมุนแก้เอียง
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return rotated
