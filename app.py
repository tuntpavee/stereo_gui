import argparse
import os
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageTk

PREVIEW_SIZE = (320, 240)
FULL_RES = (1280, 720)
FRAME_INTERVAL_MS = 30
BG_IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image.png")
ACCENT = "#d63384"


def open_camera(index):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FULL_RES[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FULL_RES[1])
    return cap


def to_photo(frame):
    preview = cv2.resize(frame, PREVIEW_SIZE)
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)))


class StereoCaptureApp:
    def __init__(self, root, left_index, right_index):
        self.root = root
        self.caps = (open_camera(left_index), open_camera(right_index))
        self.recording = False
        self.saved = 0
        self.goal = 0
        self.save_dirs = None

        root.title("Stereo Calibration Capture")
        root.geometry("1000x600")
        root.protocol("WM_DELETE_WINDOW", self.close)

        canvas = tk.Canvas(root, width=1000, height=600, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        if os.path.exists(BG_IMAGE):
            self.bg_photo = ImageTk.PhotoImage(Image.open(BG_IMAGE).resize((1000, 600)))
            canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")

        left = tk.Frame(root, bg="white")
        right = tk.Frame(root, bg="white")
        canvas.create_window(20, 20, anchor="nw", window=left)
        canvas.create_window(700, 20, anchor="nw", window=right)

        self.progress_label = tk.Label(left, text="0%", bg="white")
        self.progress_label.pack()
        self.progress = ttk.Progressbar(left, length=PREVIEW_SIZE[0] * 2)
        self.progress.pack(pady=(0, 10))

        self.cam_labels = []
        for side in ("left", "right"):
            label = tk.Label(left, text=f"{side} camera", bg="white")
            label.pack(side=side, padx=5)
            self.cam_labels.append(label)

        label_style = {"fg": ACCENT, "bg": "white", "font": ("Helvetica", 12, "bold")}
        entry_style = {"font": ("Helvetica", 12), "width": 30}

        self.count_entry = self.add_field(right, "Number of stereo pairs:", "30", label_style, entry_style)
        self.name_entry = self.add_field(right, "Folder name to create:", "calib", label_style, entry_style)
        self.base_entry = self.add_field(right, "Base path to save:", os.getcwd(), label_style, entry_style)
        tk.Button(right, text="Browse...", command=self.browse).pack(pady=(0, 10))

        self.start_button = tk.Button(right, text="Start Recording", command=self.toggle_recording, bg=ACCENT, fg="white")
        self.start_button.pack(pady=10)

        self.status = tk.Label(right, text="Ready", bg="white", fg="#555", wraplength=260, justify="left")
        self.status.pack(padx=7, pady=(0, 7), anchor="w")

        self.update_frame()

    @staticmethod
    def add_field(parent, text, default, label_style, entry_style):
        tk.Label(parent, text=text, **label_style).pack(anchor="w", padx=7, pady=(7, 0))
        entry = tk.Entry(parent, **entry_style)
        entry.insert(0, default)
        entry.pack(padx=5, pady=(0, 10))
        return entry

    def browse(self):
        folder = filedialog.askdirectory(initialdir=self.base_entry.get() or os.getcwd())
        if folder:
            self.base_entry.delete(0, tk.END)
            self.base_entry.insert(0, folder)

    def set_status(self, text, error=False):
        self.status.config(text=text, fg="#c00" if error else "#555")

    def toggle_recording(self):
        if self.recording:
            self.stop_recording(f"Stopped at {self.saved} pairs")
            return

        try:
            goal = int(self.count_entry.get())
        except ValueError:
            self.set_status("Number of pairs must be a whole number", error=True)
            return
        name = self.name_entry.get().strip()
        base = self.base_entry.get().strip()
        if goal <= 0 or not name or not base:
            self.set_status("Enter a positive pair count, a folder name and a base path", error=True)
            return

        root_dir = os.path.join(base, name)
        self.save_dirs = (os.path.join(root_dir, "left"), os.path.join(root_dir, "right"))
        for path in self.save_dirs:
            os.makedirs(path, exist_ok=True)

        self.goal = goal
        self.saved = 0
        self.progress["value"] = 0
        self.progress_label.config(text="0%")
        self.recording = True
        self.start_button.config(text="Stop Recording")
        self.set_status(f"Saving to {root_dir}")

    def stop_recording(self, message):
        self.recording = False
        self.start_button.config(text="Start Recording")
        self.set_status(message)

    def save_pair(self, frames):
        for folder, frame in zip(self.save_dirs, frames):
            full = cv2.resize(frame, FULL_RES)
            cv2.imwrite(os.path.join(folder, f"frame_{self.saved:04d}.jpg"), full)
        self.saved += 1
        percent = self.saved / self.goal * 100
        self.progress["value"] = percent
        self.progress_label.config(text=f"{int(percent)}%")
        if self.saved >= self.goal:
            self.stop_recording(f"Done: {self.saved} pairs saved")

    def update_frame(self):
        frames = []
        for cap, label in zip(self.caps, self.cam_labels):
            ok, frame = cap.read()
            frames.append(frame if ok else None)
            if ok:
                photo = to_photo(frame)
                label.configure(image=photo)
                label.image = photo

        if self.recording:
            if all(f is not None for f in frames):
                self.save_pair(frames)
            else:
                self.set_status("A camera returned no frame; pair skipped", error=True)

        self.root.after(FRAME_INTERVAL_MS, self.update_frame)

    def close(self):
        for cap in self.caps:
            cap.release()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Capture synchronized stereo image pairs for calibration.")
    parser.add_argument("--left", type=int, default=0, help="left camera index")
    parser.add_argument("--right", type=int, default=1, help="right camera index")
    args = parser.parse_args()

    root = tk.Tk()
    StereoCaptureApp(root, args.left, args.right)
    root.mainloop()


if __name__ == "__main__":
    main()
