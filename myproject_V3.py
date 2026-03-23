import cv2
import numpy as np

def find_markers(image, min_area=200):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zone_x_min = w * 0.95 
    zone_x_max = w
    zone_y_min = 0        
    zone_y_max = h * 0.05

    markers = []
    for c in cnts:
        x, y, wc, hc = cv2.boundingRect(c)
        area = wc * hc
        if area > min_area:
            cx, cy = x + wc // 2, y + hc // 2
            if zone_x_min <= cx <= zone_x_max and zone_y_min <= cy <= zone_y_max:
                markers.append((cx, cy))
    return markers

def fix_orientation(image):
    h, w = image.shape[:2]
    target = None
    for i in range(4):
        markers = find_markers(image)
        if not markers:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            continue

        target = max(markers, key=lambda m: (m[0], -m[1]))
        cx, cy = target
        if cx > w * 0.95 and cy < h * 0.05:
            return image, target
        else:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image, target

def find_corners_by_hough(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 200, minLineLength=200, maxLineGap=10)
    if lines is None: return None
    verticals, horizontals = [], []
    for x1, y1, x2, y2 in lines[:,0]:
        if abs(x1-x2) < 20: verticals.append(x1)
        elif abs(y1-y2) < 20: horizontals.append(y1)
    if not verticals or not horizontals: 
        return None
    x_left, x_right = min(verticals), max(verticals)
    y_top, y_bottom = min(horizontals), max(horizontals)
    return np.array([(x_left,y_top),(x_right,y_top),(x_right,y_bottom),(x_left,y_bottom)], dtype="float32")

def detect_student_id(region, num_digits=10, choices=10, top_offset=0):
    h, w = region.shape
    usable_h = h - top_offset
    col_w = w // num_digits
    row_h = usable_h // choices
    student_id = ""
    for d in range(num_digits):
        col = region[top_offset:top_offset+usable_h, d*col_w:(d+1)*col_w]
        scores = []
        for r in range(choices):
            y1, y2 = r*row_h, (r+1)*row_h
            cell = col[y1:y2, :]
            scores.append(cv2.countNonZero(cell))
        scores = np.array(scores)
        digit = "?" if scores.max() < 50 else str(scores.argmax())
        student_id += digit
    return student_id

def detect_answers(region, num_q=50, choices=5, ratio_thresh=0.25,
                   top_offset=20, bottom_offset=0, h_adj=0, w_adj=0, debug=False, debug_name=None):
    h, w = region.shape
    usable_h = h - top_offset - bottom_offset - h_adj
    usable_w = w - w_adj
    row_h = usable_h // num_q
    col_w = usable_w // choices
    answers = []
    debug_img = cv2.cvtColor(region, cv2.COLOR_GRAY2BGR) if debug else None

    for q in range(num_q):
        filled_choices = []
        for c in range(choices):
            x1 = c * col_w
            x2 = (c + 1) * col_w
            y1 = top_offset + q * row_h
            y2 = top_offset + (q + 1) * row_h
            cell = region[y1:y2, x1:x2]

            if cell.size == 0:
                filled_ratio = 0.0
            else:
                filled = cv2.countNonZero(cell)
                cell_area = cell.shape[0] * cell.shape[1]
                filled_ratio = filled / float(cell_area) if cell_area > 0 else 0.0

            if filled_ratio > ratio_thresh:
                filled_choices.append(c)

            if debug:
                color = (0,255,0) if filled_ratio > ratio_thresh else (0,0,255)
                cv2.rectangle(debug_img, (x1,y1), (x2,y2), color, 1)
                # write ratio text small
                cv2.putText(debug_img, f"{filled_ratio:.2f}", (x1+3, y1+12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)

        if len(filled_choices) == 0:
            chosen = -1
        elif len(filled_choices) == 1:
            chosen = filled_choices[0]
        else:
            chosen = -2
        answers.append(chosen)

    if debug and debug_name:
        cv2.imwrite(debug_name, debug_img)
    return answers

def process_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (1654, 2339))
    fixed_img, _ = fix_orientation(img)
    H, W = fixed_img.shape[:2]

    roi_id = fixed_img[int(H*0.10):int(H*0.33), int(W*0.45):int(W*0.75)]
    warp_id = None
    corners_id = find_corners_by_hough(roi_id)
    if corners_id is not None:
        dst = np.array([[0,0],[450,0],[450,200],[0,200]], dtype="float32")
        M = cv2.getPerspectiveTransform(corners_id, dst)
        warp_id = cv2.warpPerspective(roi_id, M, (450,200))

    roi_ans = fixed_img[int(H*0.329):int(H*0.9), int(W*0.01):int(W*0.95)]
    warp_ans = None
    corners_ans = find_corners_by_hough(roi_ans)
    if corners_ans is not None:
        dst = np.array([[0,0],[1400,0],[1400,2000],[0,2000]], dtype="float32")
        M = cv2.getPerspectiveTransform(corners_ans, dst)
        warp_ans = cv2.warpPerspective(roi_ans, M, (1400,2000))

    return fixed_img, warp_id, warp_ans

if __name__ == "__main__":
    fixed_img, warp_id, warp_ans = process_image("IMG_2.jpg")

    if warp_id is not None:
        gray = cv2.cvtColor(warp_id, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        thresh_id = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        sid = detect_student_id(thresh_id, num_digits=10, choices=10, top_offset=40)
        print("รหัสนักศึกษา:", sid)

    if warp_ans is not None:
        gray = cv2.cvtColor(warp_ans, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        answer_key = {}
        with open("Answer.txt") as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                answer_key[i] = int(line.strip()) - 1

        num_questions = len(answer_key)
        choices_ans = 5

        col1 = thresh[120:2335, 40:240]
        col2 = thresh[120:2335, 270:475]
        col1_answers = detect_answers(col1, num_q=35, choices=choices_ans,
                                      ratio_thresh=0.25, top_offset=20,
                                      debug=True, debug_name="debug_col1.jpg")
        col2_answers = detect_answers(col2, num_q=35, choices=choices_ans,
                                      ratio_thresh=0.25, top_offset=20,
                                      debug=True, debug_name="debug_col2.jpg")

        student_answers = col1_answers + col2_answers
        student_answers = student_answers[:num_questions]

        score = 0
        for i, ans in enumerate(student_answers):
            if i >= num_questions:
                break
            if ans == answer_key[i]:
                score += 1

        print("คะแนน:", score, "/", num_questions)
        for i, ans in enumerate(student_answers):
            if ans == -1:
                print(f"ข้อ {i+1}: นักเรียนไม่ฝน | เฉลย {answer_key[i]+1} | 0")
            elif ans == -2:
                print(f"ข้อ {i+1}: นักเรียนฝนหลายคำตอบ | เฉลย {answer_key[i]+1} | 0")
            else:
                correct = "1" if ans == answer_key[i] else "0"
                print(f"ข้อ {i+1}: นักเรียนตอบ {ans+1} | เฉลย {answer_key[i]+1} | {correct}")
