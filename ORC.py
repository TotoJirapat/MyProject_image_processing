import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import pytesseract
import cv2
 
# ------------------------------
# Windows: ระบุ path ไปยัง tesseract.exe
# ------------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
 
class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OCR Program")
        self.root.geometry("800x600")
 
        # --- ปุ่มเลือกภาพ ---
        self.btn_upload = tk.Button(root, text="Select image file", command=self.upload_file)
        self.btn_upload.pack(pady=10)
 
        # --- แสดงภาพ ---
        self.lbl_image = tk.Label(root)
        self.lbl_image.pack(pady=10)
 
        # --- ปุ่มทำ OCR ---
        self.btn_ocr = tk.Button(root, text="Start OCR", command=self.do_ocr)
        self.btn_ocr.pack(pady=10)
 
        # --- กล่องแสดงผลข้อความที่แปลงได้ ---
        tk.Label(root, text="Result OCR:").pack()
        self.txt_result = tk.Text(root, height=10, wrap="word")
        self.txt_result.pack(fill="both", expand=True, padx=10, pady=10)
 
        # --- เก็บ path ภาพที่เลือกไว้ ---
        self.image_path = None
 
    # --------------------------------------
    # ฟังก์ชันสำหรับอัปโหลดไฟล์ภาพ
    # --------------------------------------
    def upload_file(self):
        filetypes = [("Image files", "*.png;*.jpg;*.jpeg;*.bmp"), ("All files", "*.*")]
        filepath = filedialog.askopenfilename(title="Select image file", filetypes=filetypes)
        if filepath:
            self.image_path = filepath
 
            # แสดงภาพบน GUI
            img = Image.open(filepath)
            img.thumbnail((400, 300))
            img_tk = ImageTk.PhotoImage(img)
            self.lbl_image.configure(image=img_tk)
            self.lbl_image.image = img_tk  # เก็บอ้างอิงไว้ไม่ให้ถูกเก็บโดย GC
 
    # --------------------------------------
    # ฟังก์ชัน OCR
    # --------------------------------------
    def do_ocr(self):
        if not self.image_path:
            messagebox.showwarning("Alert", "Please select image file!")
            return
 
        # โหลดภาพด้วย OpenCV
        image = cv2.imread(self.image_path)
        if image is None:
            messagebox.showerror("Error", "Cannot open file")
            return
 
        # Preprocessing
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # แปลงเป็นภาพเทา
        thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]  # Binarization
 
        # OCR: ภาษาไทย + อังกฤษ
        try:
            text = pytesseract.image_to_string(thresh, lang="tha+eng")
        except pytesseract.TesseractError as e:
            messagebox.showerror("OCR Error", f"{e}")
            return
 
        # แสดงข้อความที่แปลงได้ใน Text Box
        self.txt_result.delete(1.0, tk.END)
        self.txt_result.insert(tk.END, text)
 
# --------------------------------------
# เรียกใช้งานโปรแกรม
# --------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()