import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

 
def contours_rec(contours, min_area=1000):
    rectcon = []
    for i in contours:
        area = cv2.contourArea(i)
        if area > min_area:
            peri = cv2.arcLength(i, True)
            approx = cv2.approxPolyDP(i, 0.02 * peri, True)
            if len(approx) == 4:
                rectcon.append(i)
    rectcon = sorted(rectcon, key=cv2.contourArea, reverse=True)
    return rectcon

def getcorner(cont):
    peri = cv2.arcLength(cont, True)
    approx = cv2.approxPolyDP(cont, 0.02 * peri, True)
    return approx

def reorder(myPoints):
    mypoints = myPoints.reshape((4, 2))
    mypointsnew = np.zeros((4,1,2),np.int32)
    add = mypoints.sum(1)
    mypointsnew[0] = mypoints[np.argmin(add)]
    mypointsnew[3] = mypoints[np.argmax(add)]
    diff = np.diff(mypoints, axis=1)
    mypointsnew[1] = mypoints[np.argmin(diff)]
    mypointsnew[2] = mypoints[np.argmax(diff)]
    return mypointsnew


def process_omr(img):
    imgcontours = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # กลับหัว
    sum = np.sum(gray[0:10, -50:] < 100)
    if sum < 50:
        img = cv2.rotate(img, cv2.ROTATE_180)
        gray = cv2.rotate(gray, cv2.ROTATE_180)

    blur = cv2.GaussianBlur(gray, (5, 5), 1)
    canny = cv2.Canny(blur, 10, 50)
    contours,_ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rectcon = contours_rec(contours)

    if len(rectcon) < 2:
        return None, None, "", 0, []

    bigcontour = reorder(getcorner(rectcon[0]))
    stuid = reorder(getcorner(rectcon[1]))

    
    pt_1 = np.float32(bigcontour)
    pt_2 = np.float32([[0,0],[700,0],[0,800],[700,800]])
    matrix = cv2.getPerspectiveTransform(pt_1,pt_2)
    imgWarpColored = cv2.warpPerspective(img,matrix,(700,800))

    pts_1 = np.float32(stuid)
    pts_2 = np.float32([[0,0],[500,0],[0,300],[500,300]])
    matrixS = cv2.getPerspectiveTransform(pts_1,pts_2)
    imgStuidColored = cv2.warpPerspective(img,matrixS,(500,300))

    
    imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
    imgThresh = cv2.threshold(imgWarpGray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    imgStuidGray = cv2.cvtColor(imgStuidColored, cv2.COLOR_BGR2GRAY)
    imgStuidThresh = cv2.threshold(imgStuidGray, 200, 255, cv2.THRESH_BINARY_INV)[1]

    # หาคำตอบ
    check = ["1","2","3","4"]
    with open("Answer.txt", "r", encoding="utf-8") as f:
        answer_key = f.read().split()

    answers = []
    score = 0

    # หาตำแหน่งช่องคำตอบ
    step_x, step_y = 21, 19
    start_x_col1, start_y_col1 = 64, 30
    start_x_col2, start_y_col2 = 64, 145

    for col in range(2):
        start_y = start_y_col1 if col == 0 else start_y_col2
        for i in range(35 if col==0 else 15):
            q_idx = i + col*35
            if q_idx >= len(answer_key): break
            x = start_x_col1 + i*step_x
            row_vals = []
            for c in range(4):
                y = start_y + c*step_y
                box = imgThresh[x-8:x+11, y-6:y+10]
                total_white = cv2.countNonZero(box)
                row_vals.append(total_white)
                cv2.rectangle(imgWarpColored,(y-6,x-8),(y+10,x+11),(255,0,0),1)

            marked = [i for i,v in enumerate(row_vals) if v>80]
            if len(marked)==1:
                ans = check[marked[0]]
            else:
                ans = "Not clear"
            answers.append(ans)

            if ans == answer_key[q_idx]:
                score += 1
                color=(0,255,0)
            else:
                color=(0,0,255)

            if ans in check:
                y = start_y + (int(ans)-1)*step_y
                cv2.rectangle(imgWarpColored,(y-6,x-8),(y+10,x+11),color,2)

    # อ่านรหัสนักศึกษา 
    number = ["0","1","2","3","4","5","6","7","8","9"]
    stuid_number = ""
    col_positions = np.linspace(39, 480, 10, dtype=int)
    for x in col_positions:
        col_vals = []
        for y in range(75, 295, 23):
            box = imgStuidThresh[y-10:y+10, x-15:x+15]
            total_white = cv2.countNonZero(box)
            col_vals.append(total_white)
            cv2.rectangle(imgStuidColored,(x-15,y-10),(x+15,y+10),(255,0,0),1)

        marked = [i for i,v in enumerate(col_vals) if v>200]
        if len(marked)==1:
            stuid_number += number[marked[0]]
        else:
            stuid_number += " "

    return imgWarpColored, imgStuidColored, stuid_number, score, answer_key


# GUI 
class OMR_GUI:
    def __init__(self, master):
        self.master = master
        master.title("OMR Checker")
        master.geometry("900x900")

        self.btn_load = tk.Button(master, text="เลือกภาพ", command=self.load_image)
        self.btn_load.pack(pady=10)

        self.btn_process = tk.Button(master, text="ประมวลผล OMR", command=self.process_image)
        self.btn_process.pack(pady=10)

        self.lbl_stuid = tk.Label(master, text="รหัสนักศึกษา: ", font=("Arial",14))
        self.lbl_stuid.pack(pady=10)

        self.lbl_score = tk.Label(master, text="คะแนน: ", font=("Arial",14))
        self.lbl_score.pack(pady=10)

        self.canvas_stuid = tk.Canvas(master, width=500, height=300)
        self.canvas_stuid.pack(side="left", padx=20, pady=10)

        self.canvas_warp = tk.Canvas(master, width=900, height=850)
        self.canvas_warp.pack(side="right", padx=10, pady=10)

        self.img_path = None
        self.img = None

    def load_image(self):
        self.img_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if self.img_path:
            self.img = cv2.imread(self.img_path)

    def process_image(self):
        if self.img_path is None:
            messagebox.showwarning("เตือน", "กรุณาเลือกภาพก่อน!")
            return

        result = process_omr(self.img.copy())
        if result[0] is None:
            messagebox.showerror("Error", "ตรวจไม่พบกรอบ OMR หรือรหัสนักศึกษา")
            return

        imgWarpColored, imgStuidColored, stuid_number, score, answer_key = result

        # แสดงภาพ
        stuid_img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(imgStuidColored, cv2.COLOR_BGR2RGB)))
        warp_img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2RGB)).resize((400,500)))

        self.canvas_stuid.create_image(0,0, anchor="nw", image=stuid_img)
        self.canvas_stuid.image = stuid_img

        self.canvas_warp.create_image(0,0, anchor="nw", image=warp_img)
        self.canvas_warp.image = warp_img

        self.lbl_stuid.config(text=f"รหัสนักศึกษา: {stuid_number}")
        self.lbl_score.config(text=f"รวมคะแนน: {score} / {len(answer_key)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = OMR_GUI(root)
    root.mainloop()
