from ultralytics import YOLO
import cv2
from tkinter import Tk, filedialog, Button, Frame, Canvas, NW
from PIL import Image, ImageTk

# -------------------------------
# Load YOLOv8m pre-trained model
# -------------------------------
model = YOLO("yolov8m.pt")  # Medium model for accurate object detection

# -------------------------------
# Function to open and detect objects in an image
# -------------------------------
def open_image():
    global img, img_tk, canvas_img

    # Open file dialog to select an image
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
    if not file_path:
        return

    # Read the image with OpenCV
    img = cv2.imread(file_path)
    if img is None:
        print("Error: Image not found.")
        return

    # Convert BGR to RGB for YOLO
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Run object detection
    results = model(img_rgb)
    res = results[0]  # Get detection results for the first image

    # Extract bounding boxes, confidence scores, and class labels
    boxes = res.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
    confs = res.boxes.conf.cpu().numpy()  # confidence scores
    labels = res.boxes.cls.cpu().numpy()  # class indices

    # Draw bounding boxes and labels on the image
    for i in range(len(boxes)):
        x1, y1, x2, y2 = map(int, boxes[i])
        conf = confs[i]
        label = int(labels[i])
        name = model.names[label]

        # Adjust label position slightly to avoid cutting off at top
        label_y = max(y1 - 30, 60)

        # Draw rectangle: blue color (BGR), thickness 3
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 3)

        # Draw label text: object name + confidence, font scale 1, thickness 3
        cv2.putText(img, f"{name} {conf:.2f}", (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    # Convert OpenCV image to PIL for Tkinter
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    # Resize image to fit the canvas while maintaining aspect ratio
    canvas_width = canvas.winfo_width()
    canvas_height = canvas.winfo_height()
    img_pil.thumbnail((canvas_width, canvas_height))

    # Convert to ImageTk for display
    img_tk = ImageTk.PhotoImage(img_pil)

    # Display the image on canvas
    canvas.delete("all")
    canvas_img = canvas.create_image(0, 0, anchor=NW, image=img_tk)
    canvas.image = img_tk  # Keep reference to avoid garbage collection

# -------------------------------
# Setup Tkinter GUI
# -------------------------------
root = Tk()
root.title("YOLOv8m Object Detection GUI")
root.geometry("500x400")  # Window size 500x400

# Frame for buttons
frame = Frame(root)
frame.pack(fill="x", padx=5, pady=5)
btn_open = Button(frame, text="Open Image", command=open_image)
btn_open.pack(side="left")

# Canvas to display the main image
canvas = Canvas(root, bg="gray")
canvas.pack(fill="both", expand=True)
canvas_img = None

root.mainloop()
