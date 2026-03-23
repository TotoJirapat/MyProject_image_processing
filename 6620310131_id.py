import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import pytesseract
import cv2
import re
import numpy as np

#path ไปที่ tesseract.exe

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OCR Program")
        self.root.geometry("800x600")

        #ปุ่มเลือกภาพ 
        self.btn_upload = tk.Button(root, text="Select image file", command=self.upload_file)
        self.btn_upload.pack(pady=10)

        #แสดงภาพ
        self.lbl_image = tk.Label(root)
        self.lbl_image.pack(pady=10)

        #ปุ่มทำOCR
        self.btn_ocr = tk.Button(root, text="Start OCR", command=self.do_ocr)
        self.btn_ocr.pack(pady=10)

        #กล่องแสดงผล
        tk.Label(root, text="เลขบัตรประชาชน 13 หลัก").pack()
        self.txt_result = tk.Text(root, height=3, wrap="word", font=("Arial", 16), fg="blue")
        self.txt_result.pack(fill="both", expand=False, padx=10, pady=10)

        self.image_path = None

    def upload_file(self):
        filetypes = [("Image files", "*.png;*.jpg;*.jpeg;*.bmp"), ("All files", "*.*")]
        filepath = filedialog.askopenfilename(title="Select image file", filetypes=filetypes)
        if filepath:
            self.image_path = filepath
            img = Image.open(filepath)
            img.thumbnail((400, 300))
            img_tk = ImageTk.PhotoImage(img)
            self.lbl_image.configure(image=img_tk)
            self.lbl_image.image = img_tk

    def do_ocr(self):
        if not self.image_path:
            messagebox.showwarning("Alert", "Please select image file!")
            return

        #ทำเบื้องต้น
        image = cv2.imread(self.image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        #ลดnoise
        blur = cv2.medianBlur(gray, 3)

        #adaptive threshold
        thresh = cv2.adaptiveThreshold(
            blur, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 10
        )

        #OCR
        try:
            text = pytesseract.image_to_string(thresh, lang="tha+eng")
        except pytesseract.TesseractError as e:
            messagebox.showerror("OCR Error", f"{e}")
            return

        #Regex จับเลข 13 หลัก
        candidates = re.findall(r"\d[\d\s-]{11,}\d", text)

        id_number = None
        for c in candidates:
            #เอาช่องว่าง/ขีดออก
            cleaned = re.sub(r"[\s-]", "", c)
            if len(cleaned) == 13:
                id_number = cleaned
                break

        self.txt_result.delete(1.0, tk.END)
        if id_number:
            self.txt_result.insert(tk.END, id_number)
        else:
            self.txt_result.insert(tk.END, "ไม่พบเลข 13 หลัก")
#เรียกใช้งานโปรแกรม
if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()
