import cv2
import numpy as np
import zipfile
import os
 
# แตกไฟล์ dataset.zip ไปยังโฟลเดอร์ dataset
with zipfile.ZipFile('dataset.zip', 'r') as zip_ref:
    zip_ref.extractall('dataset')
 
# สร้างรายชื่อไฟล์ตัวอย่าง
sample_dir = 'dataset'
sample_files = [f for f in os.listdir(sample_dir) if f.lower().endswith('.png')]
 
def get_main_contour(img_path):
    img = cv2.imread(img_path, 0)
    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        return contours[0]
    return None
 
def recognize_char(test_img_path):
    test_cnt = get_main_contour(test_img_path)
    if test_cnt is None:
        return None, None
    best_score = float('inf')
    best_file = None
    for sample_file in sample_files:
        sample_path = os.path.join(sample_dir, sample_file)
        sample_cnt = get_main_contour(sample_path)
        if sample_cnt is not None:
            score = cv2.matchShapes(test_cnt, sample_cnt, cv2.CONTOURS_MATCH_I1, 0.0)
            if score < best_score:
                best_score = score
                best_file = sample_file
    return best_file, best_score
 
# ตรวจสอบ char_test1.png
char1_file, score1 = recognize_char('char_test1.png')
print(f'char_test1.png คล้ายกับไฟล์: {char1_file} (score={score1})')
 
# ตรวจสอบ char_test2.png
char2_file, score2 = recognize_char('char_test2.png')
print(f'char_test2.png คล้ายกับไฟล์: {char2_file} (score={score2})')