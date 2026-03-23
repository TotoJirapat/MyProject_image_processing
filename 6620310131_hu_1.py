import cv2
import numpy as np
import os

def preprocess_image(image_path, size=(128, 128)):
    image = cv2.imread(image_path, 0)
    if image is None:
        return None
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    x, y, w, h = cv2.boundingRect(contours[0])
    cropped = binary[y:y+h, x:x+w]

    resized = cv2.resize(cropped, size, interpolation=cv2.INTER_AREA)
    
    resized = cv2.bitwise_not(resized)
    return resized

def get_hu_moments(image_path):
    img = preprocess_image(image_path)
    if img is None:
        return None

    moments = cv2.moments(img)
    hu_moments = cv2.HuMoments(moments)
    
    for i in range(0, 7):
        hu_moments[i] = -1 * np.sign(hu_moments[i]) * np.log10(abs(hu_moments[i]) + 1e-10)
    return hu_moments.flatten()


def load_reference_data(folder_path):
    ref_data = {}
    for filename in os.listdir(folder_path):
        if filename.endswith(".png"):
            label = filename.split('.')[0]  
            path = os.path.join(folder_path, filename)
            hu = get_hu_moments(path)
            if hu is not None:
                ref_data[label] = hu
    return ref_data


def recognize_char(test_path, ref_data):
    test_hu = get_hu_moments(test_path)
    if test_hu is None:
        return None

    min_dist = float('inf')
    match_label = None

    for label, ref_hu in ref_data.items():
        dist = np.linalg.norm(test_hu - ref_hu) 
        if dist < min_dist:
            min_dist = dist
            match_label = label

    return match_label


ref_folder = "dataset"  
reference_data = load_reference_data(ref_folder)

test_images = ["char_test1.png", "char_test2.png"]

for test in test_images:
    result = recognize_char(test, reference_data)
    print(f"{test} คือตัวอักษรที่น่าจะใกล้เคียงสุด: {result}")
