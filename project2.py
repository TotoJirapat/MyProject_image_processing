import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


# ===================== ฟังก์ชัน OMR =====================
def contours_rec(contours):
    rectcon = []
    for i in contours:
        area = cv2.contourArea(i)
        if area > 50:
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

# ===================== process OMR =====================
def process_omr(img):
    imgcontours = img.copy()
    imgbigcontours = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sum_val = 0
    for i in range(10):
        for j in range(((gray.shape[1])-50), gray.shape[1]):
            if gray[i,j] <100:
                sum_val += 1
    if sum_val < 50:
        img = cv2.rotate(img, cv2.ROTATE_180)
        gray = cv2.rotate(gray, cv2.ROTATE_180)

    blur = cv2.GaussianBlur(gray, (5, 5), 1)
    canny = cv2.Canny(blur, 10, 50)

    contours,hierarchy = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rectcon = contours_rec(contours)

    bigcontour = getcorner(rectcon[0])
    stuid = getcorner(rectcon[1])

    if bigcontour.size != 0 and stuid.size != 0:
        bigcontour = reorder(bigcontour)
        stuid = reorder(stuid)

        pt1 = np.float32(bigcontour)
        pt2 = np.float32([[0,0],[700,0],[0,800],[700,800 ]])
        matrix = cv2.getPerspectiveTransform(pt1,pt2)
        imgWarpColored = cv2.warpPerspective(img,matrix,(700,800))

        pts1 = np.float32(stuid)
        pts2 = np.float32([[0,0],[500,0],[0,300],[500,300 ]])
        matrixS = cv2.getPerspectiveTransform(pts1,pts2)
        imgStuidColored = cv2.warpPerspective(img,matrixS,(500,300))

        # Threshold
        imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
        imgThresh = cv2.threshold(imgWarpGray, 200, 255, cv2.THRESH_BINARY_INV)[1]

        imgStuidGray = cv2.cvtColor(imgStuidColored, cv2.COLOR_BGR2GRAY)
        imgStuidThresh = cv2.threshold(imgStuidGray, 200, 255, cv2.THRESH_BINARY_INV)[1]

        # Answer key
        tick = ["1","2","3","4"]
        no = 1
        answers = []
        score = 0

        with open("Answer.txt", "r", encoding="utf-8") as f:
            answer_key = f.read().split()

        for x in range(64, 780, 21):
            row_vals = []
            for y in range(30, 88, 19):
                box = imgThresh[x-8:x+11, y-6:y+10]
                total_white = cv2.countNonZero(box)
                row_vals.append(total_white)
                cv2.rectangle(imgWarpColored, (y-6, x-8), (y+10, x+11), (255,0,0), 1)

            marked_indices = [i for i, val in enumerate(row_vals) if val > 80]
            if len(marked_indices) == 1:
                ans = tick[marked_indices[0]]
            elif len(marked_indices) > 1:
                ans = "ติกหลายข้อ"
            else:
                ans = "ไม่ติ๊กเลย"
            answers.append(ans)
            no += 1

        for x in range(64, 379, 21):
            row_vals = []
            for y in range(145,225,20):
                box = imgThresh[x-8:x+11, y-6:y+10]
                total_white = cv2.countNonZero(box)
                row_vals.append(total_white)
                cv2.rectangle(imgWarpColored, (y-6, x-8), (y+10, x+11), (255,0,0), 1)

            marked_indices = [i for i, val in enumerate(row_vals) if val > 80]
            if len(marked_indices) == 1:
                ans = tick[marked_indices[0]]
            elif len(marked_indices) > 1:
                ans = "ติกหลายข้อ"
            else:
                ans = "ไม่ติ๊กเลย"
            answers.append(ans)
            no += 1

        # วาดกรอบสีถูก/ผิด
        for i, ans in enumerate(answers):
            if i < len(answer_key):
                if ans == answer_key[i]:
                    result = "ถูก"
                    score += 1
                    color = (0,255,0)
                else:
                    result = "ผิด"
                    color = (0,0,255)
            else:
                color = (0,0,255)

            if ans in tick:
                if i < 35:
                    x = 64 + i*21
                    y = 30 + (int(ans)-1)*19
                else:
                    ii = i-35
                    x = 64 + ii*21
                    y = 145 + (int(ans)-1)*20
                cv2.rectangle(imgWarpColored, (y-6, x-8), (y+10, x+11), color, 2)

        # อ่านรหัสนักศึกษา
        number = ["0","1","2","3","4","5","6","7","8","9"]
        stuid_number = ""
        for x in range(35 , 500, 48):
            col_vals = []
            for y in range(75 , 300 , 23):
                box = imgStuidThresh[ y-10:y+10 , x-15: x+15 ]
                total_white = cv2.countNonZero(box)
                col_vals.append(total_white)
                cv2.rectangle(imgStuidColored, (x-15, y-10), (x+15, y+10), (255,0,0), 1)

            marked = [i for i, val in enumerate(col_vals) if val > 200]
            if len(marked) == 1:
                ans = number[marked[0]]
            else:
                ans = " "
            stuid_number += ans

    return imgWarpColored, imgStuidColored, stuid_number, score, answer_key

# ===================== GUI =====================
class OMR_GUI:
    def __init__(self, master):
        self.master = master
        master.title("OMR Checker")
        master.geometry("1600x900")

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
            # messagebox.showinfo("โหลดภาพ", "โหลดภาพสำเร็จ!")

    def process_image(self):
        if self.img_path is None:
            messagebox.showwarning("เตือน", "กรุณาเลือกภาพก่อน!")
            return

        imgWarpColored, imgStuidColored, stuid_number, score, answer_key = process_omr(self.img.copy())

        stuid_img = cv2.cvtColor(imgStuidColored, cv2.COLOR_BGR2RGB)
        stuid_img = Image.fromarray(stuid_img)
        stuid_img = ImageTk.PhotoImage(stuid_img)

        warp_img = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2RGB)
       
        warp_img = Image.fromarray(warp_img).resize((400,500))
        warp_img = ImageTk.PhotoImage(warp_img)

        self.canvas_stuid.create_image(0,0, anchor="nw", image=stuid_img)
        self.canvas_stuid.image = stuid_img

        self.canvas_warp.create_image(0,0, anchor="nw", image=warp_img)
        self.canvas_warp.image = warp_img

        self.lbl_stuid.config(text=f"รหัสนักศึกษา: {stuid_number}")
        self.lbl_score.config(text=f"รวมคะแนน: {score} / {len(answer_key)}")

# ===================== Run GUI =====================
root = tk.Tk()
app = OMR_GUI(root)
root.mainloop()
