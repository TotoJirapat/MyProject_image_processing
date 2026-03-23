import cv2
import numpy as np

# อ่านไฟล์เฉลย
def read_answer_key(path):
    with open(path, "r", encoding="utf8") as f:
        data = f.read().strip().split()
    return [int(y) for y in data]

# ตรวจว่ากระดาษกลับหัวหรือไม่
def check_rotation(gray_img):
    h, w = gray_img.shape
    roi_tl = gray_img[0:120, 0:120]
    roi_br = gray_img[h-120:h, w-120:w]
    if np.mean(roi_br) < np.mean(roi_tl):
        return 180
    return 0

#หาวงกลม (bubble)
def detect_bubbles(gray_img):
    blur = cv2.GaussianBlur(gray_img, (5, 5), 0)
    _, th = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    for c in contours:
        area = cv2.contourArea(c)
        if 80 < area < 4000:
            per = cv2.arcLength(c, True)
            if per == 0:
                continue
            circularity = 4*np.pi*area / (per*per)
            if circularity > 0.45:
                (x, y), r = cv2.minEnclosingCircle(c)
                bubbles.append((int(x), int(y), int(r), c))
    return bubbles, th

# ดูว่าวงกลมถูกฝนหรือไม่
def is_filled(bubble, thresh_img, ratio_thresh=0.35):
    x, y, r, cont = bubble
    mask = np.zeros(thresh_img.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cont], -1, 255, -1)
    filled_pixels = cv2.countNonZero(
        cv2.bitwise_and(thresh_img, thresh_img, mask=mask))
    area = cv2.countNonZero(mask)
    if area == 0:
        return False
    return (filled_pixels / float(area)) > ratio_thresh

#จัดกลุ่ม bubble
def group_bubbles(bubbles, choices_per_q=4):
    if not bubbles:
        return []
    bubbles_sorted = sorted(bubbles, key=lambda b: (b[1], b[0]))
    groups = []
    row = []
    last_y = bubbles_sorted[0][1]
    for b in bubbles_sorted:
        if abs(b[1] - last_y) < 20:
            row.append(b)
        else:
            groups.append(sorted(row, key=lambda bb: bb[0]))
            row = [b]
        last_y = b[1]
    if row:
        groups.append(sorted(row, key=lambda bb: bb[0]))
    questions = []
    for g in groups:
        for i in range(0, len(g), choices_per_q):
            if len(g[i:i+choices_per_q]) == choices_per_q:
                questions.append(g[i:i+choices_per_q])
    return questions

# ตรวจข้อสอบและคืนคะแนนรวม
def grade_exam(image_path, answer_key, choices_per_q=4):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # หมุนกลับถ้ากลับหัว
    rot = check_rotation(gray)
    if rot == 180:
        gray = cv2.rotate(gray, cv2.ROTATE_180)

    # หาวงกลม
    bubbles, th = detect_bubbles(gray)
    questions = group_bubbles(bubbles, choices_per_q=choices_per_q)

    score = 0
    for i, q in enumerate(questions):
        if i >= len(answer_key):
            break
        chosen = [j+1 for j, b in enumerate(q) if is_filled(b, th)]
        if len(chosen) == 1 and chosen[0] == answer_key[i]:
            score += 1
    return score

if __name__ == "_main_":
    key = read_answer_key("Answer.txt")  #เฉลย 50 ข้อ
    score = grade_exam("IMG_1.jpg", key)
    print("คะแนนรวม:", score, "/", len(key))
    
    
