import cv2
import numpy as np
import os
import zipfile
from collections import defaultdict

# ===== 0) แตก dataset.zip ถ้ายังไม่แตก =====
zip_path = "dataset.zip"
dataset_path = "dataset"
if not os.path.exists(dataset_path) and os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(dataset_path)
    print(f"Extracted {zip_path} -> {dataset_path}")

# ---------- Utilities ----------
def ensure_white_foreground(gray_or_bin):
    """รับภาพเทา/ไบนารี -> คืนภาพไบนารีที่ตัวอักษรเป็นสีขาว (255)"""
    if len(gray_or_bin.shape) == 3:
        img = cv2.cvtColor(gray_or_bin, cv2.COLOR_BGR2GRAY)
    else:
        img = gray_or_bin.copy()
    # ใช้ Otsu เพื่อตัดค่าอัตโนมัติ
    _, bin0 = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ให้ foreground เป็นขาว
    if np.sum(bin0 == 255) < np.sum(bin0 == 0):
        bin0 = cv2.bitwise_not(bin0)
    return bin0

def crop_to_bbox(binary):
    coords = cv2.findNonZero(binary)
    x, y, w, h = cv2.boundingRect(coords)
    return binary[y:y+h, x:x+w]

def deskew(binary):
    coords = np.column_stack(np.where(binary > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = binary.shape
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

def preprocess(image_path, size=120):
    img = cv2.imread(image_path, 0)
    binw = ensure_white_foreground(img)
    binw = crop_to_bbox(binw)
    binw = deskew(binw)
    binw = crop_to_bbox(binw)  # crop อีกครั้งหลังหมุน
    binw = cv2.resize(binw, (size, size), interpolation=cv2.INTER_NEAREST)
    return binw

def count_holes(binary):
    """
    นับจำนวน 'รู' ภายในตัวอักษร (foreground=ขาว)
    ใช้ hierarchy: contour ที่มี parent != -1 คือรู
    """
    # ใช้ CCOMP เพื่อแยกชั้นนอก/ในอย่างเรียบง่าย
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    hierarchy = hierarchy[0]
    holes = 0
    for i in range(len(contours)):
        parent = hierarchy[i][3]
        if parent != -1:   # มี parent -> เป็นรูด้านใน
            holes += 1
    return holes

def hu_feature(binary):
    m = cv2.moments(binary)
    hu = cv2.HuMoments(m).astype(np.float64)
    # log scale + normalize เพื่อลดผลของสเกล
    for i in range(7):
        if hu[i] != 0:
            hu[i] = -np.sign(hu[i]) * np.log10(abs(hu[i]))
    hu = (hu - hu.mean()) / (hu.std() + 1e-9)
    return hu.flatten()

# ---------- เตรียมข้อมูลจาก dataset ----------
dataset_groups = defaultdict(list)   # {'A': [hu,...], 'B': [hu,...], 'C': [hu,...]}
if os.path.isdir(dataset_path):
    for fn in os.listdir(dataset_path):
        if fn.lower().endswith(".png"):
            p = os.path.join(dataset_path, fn)
            binw = preprocess(p)
            dataset_groups[fn[0]].append(hu_feature(binw))

def predict_with_groups(binw):
    """fallback: ใช้ Hu Moments + โหวตเฉลี่ยระยะตามกลุ่ม A/B/C"""
    test_hu = hu_feature(binw)
    best_grp, best_dist = None, float("inf")
    for g, vecs in dataset_groups.items():
        if not vecs:
            continue
        d = np.mean([np.linalg.norm(v - test_hu) for v in vecs])
        if d < best_dist:
            best_dist, best_grp = d, g
    return best_grp, best_dist

def classify_char(image_path):
    binw = preprocess(image_path)
    holes = count_holes(binw)

    # กติกาแยกแบบง่ายด้วยจำนวนรู
    if holes >= 2:
        rule_guess = 'B'
    elif holes == 1:
        rule_guess = 'A'
    else:
        rule_guess = 'C'

    # ถ้า dataset มี และอยากให้มั่นใจขึ้น: ใช้ fallback เทียบกลุ่ม
    if dataset_groups:
        grp, dist = predict_with_groups(binw)
        # ถ้า fallback ขัดแย้งกับกติกาด้วยรู ให้เชื่อ "จำนวนรู" มากกว่า
        # เพราะมันเป็นคุณสมบัติจำเพาะของ A/B/C
        final = rule_guess
        return final, holes, grp, dist
    else:
        return rule_guess, holes, None, None

# ---------- ทดสอบ ----------
for test in ["char_test1.png", "char_test2.png"]:
    if not os.path.exists(test):
        print(f"{test} not found")
        continue
    pred, holes, grp, dist = classify_char(test)
    extra = f" | fallback={grp}, dist={dist:.3f}" if grp is not None else ""
    print(f"{test} => {pred}  (holes={holes}){extra}")
