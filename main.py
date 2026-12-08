import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk

from filters import box_filter, gaussian_filter
from thresholds import niblack, bernsen, adaptive_threshold


class ImageProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ЛР3 — вариант 12: сглаживание и пороговая обработка")
        self.root.geometry("1100x600")

        self.gray_img = None

        # --- Левая панель (Управление) ---
        control_frame = tk.Frame(root, width=250)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        btn_open = tk.Button(control_frame, text="Открыть изображение", command=self.open_image)
        btn_open.pack(pady=10, fill=tk.X)

        tk.Label(control_frame, text="Выберите метод:").pack(pady=(20, 5), anchor=tk.W)

        self.method_var = tk.StringVar()
        methods = [
            "Бокс-фильтр 3x3",
            "Бокс-фильтр 5x5",
            "Гауссов фильтр 5x5",
            "Локальный порог: Ниблэк",
            "Локальный порог: Бернсен",
            "Адаптивный порог (mean - C)"
        ]
        self.combo_method = ttk.Combobox(control_frame, textvariable=self.method_var, values=methods, state="readonly")
        self.combo_method.current(0)
        self.combo_method.pack(fill=tk.X)

        btn_apply = tk.Button(control_frame, text="Применить", command=self.apply_method)
        btn_apply.pack(pady=20, fill=tk.X)

        # --- Правая панель (Изображения) ---
        image_frame = tk.Frame(root)
        image_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Исходное изображение
        src_frame = tk.Frame(image_frame)
        src_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(src_frame, text="Исходное").pack()
        self.lbl_src = tk.Label(src_frame, bg="lightgray", text="Нет изображения")
        self.lbl_src.pack(expand=True, fill=tk.BOTH, padx=5, pady=5)

        # Результат
        dst_frame = tk.Frame(image_frame)
        dst_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        tk.Label(dst_frame, text="Результат").pack()
        self.lbl_dst = tk.Label(dst_frame, bg="lightgray", text="Ожидание...")
        self.lbl_dst.pack(expand=True, fill=tk.BOTH, padx=5, pady=5)

    def open_image(self):
        filepath = filedialog.askopenfilename(
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath).convert("RGB")
            self.gray_img = np.array(img.convert("L"), dtype=np.float64)

            self.display_image(np.array(img), self.lbl_src)
            self.lbl_dst.config(image="", text="Результат появится здесь")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{e}")

    def apply_method(self):
        if self.gray_img is None:
            messagebox.showwarning("Внимание", "Сначала откройте изображение!")
            return

        method = self.method_var.get()

        if method == "Бокс-фильтр 3x3":
            res = box_filter(self.gray_img, 3)
        elif method == "Бокс-фильтр 5x5":
            res = box_filter(self.gray_img, 5)
        elif method == "Гауссов фильтр 5x5":
            res = gaussian_filter(self.gray_img, 5)
        elif method == "Локальный порог: Ниблэк":
            res = niblack(self.gray_img, size=15, k=-0.2)
        elif method == "Локальный порог: Бернсен":
            res = bernsen(self.gray_img, size=15, contrast=15)
        else:
            res = adaptive_threshold(self.gray_img, size=15, C=5)

        self.display_image(res, self.lbl_dst)

    def display_image(self, img_array, label_widget):
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        if len(img_array.shape) == 2:
            pil_img = Image.fromarray(img_array, mode="L")
        else:
            pil_img = Image.fromarray(img_array, mode="RGB")

        label_widget.update_idletasks()
        w = max(label_widget.winfo_width(), 100)
        h = max(label_widget.winfo_height(), 100)
        pil_img.thumbnail((w - 10, h - 10), Image.Resampling.LANCZOS)

        tk_img = ImageTk.PhotoImage(pil_img)

        label_widget.config(image=tk_img, text="")
        label_widget.image = tk_img


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessorApp(root)
    root.mainloop()