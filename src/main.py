"""
main.py
-------
Optik Akış ile Hareket Tespiti - Ana Uygulama (Tkinter GUI)

Çalıştırma:
    python main.py

Kullanım:
    1. "Video Sec" veya "Ornek Video" butonuna basarak bir video kaynağı seçin.
    2. Lucas-Kanade veya Farneback yöntemini seçin.
    3. "Baslat" ile oynatmayı başlatın, "Durdur" ile duraklatın.
    4. Hareket eşiği aşıldığında alt panelde uyarı belirir.
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2

from utils import cv2_to_tkinter, angle_to_unicode_arrow
from lucas_kanade import LucasKanadeTracker
from farneback import FarnebackTracker


# Sabit ayarlar
DISPLAY_WIDTH = 720       # Tkinter'da görüntülenecek video genişliği
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_VIDEO = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")


class OpticalFlowApp:
    """Optik akış uygulamasının ana penceresi."""

    def __init__(self, root):
        self.root = root
        self.root.title("Optik Akis ile Hareket Tespiti")
        self.root.configure(bg="#2b2b2b")

        # Durum değişkenleri
        self.cap = None                   # cv2.VideoCapture
        self.is_playing = False
        self.current_method = tk.StringVar(value="lucas_kanade")
        self.video_path = None

        # Takipçiler (her iki yöntem de hazır)
        self.lk_tracker = LucasKanadeTracker(motion_threshold=2.0)
        self.fb_tracker = FarnebackTracker(motion_threshold=1.5)

        self._build_ui()

    # ------------------------------------------------------------------
    # ARAYÜZ KURULUMU
    # ------------------------------------------------------------------
    def _build_ui(self):
        # Üst kontrol paneli
        control_frame = tk.Frame(self.root, bg="#2b2b2b")
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        # Buton stili
        btn_style = dict(
            font=("Segoe UI", 10, "bold"),
            bg="#3c3f41",
            fg="white",
            activebackground="#4a4d4f",
            activeforeground="white",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            cursor="hand2",
        )

        tk.Button(control_frame, text="Video Sec", command=self.select_video, **btn_style).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(
            control_frame, text="Ornek Video", command=self.load_sample_video, **btn_style
        ).pack(side=tk.LEFT, padx=4)

        # Yöntem seçimi
        method_frame = tk.Frame(control_frame, bg="#2b2b2b")
        method_frame.pack(side=tk.LEFT, padx=20)

        tk.Label(
            method_frame, text="Yontem:", bg="#2b2b2b", fg="white", font=("Segoe UI", 10)
        ).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(
            method_frame,
            text="Lucas-Kanade",
            variable=self.current_method,
            value="lucas_kanade",
            bg="#2b2b2b",
            fg="white",
            selectcolor="#3c3f41",
            activebackground="#2b2b2b",
            activeforeground="white",
            font=("Segoe UI", 10),
            command=self.on_method_change,
        ).pack(side=tk.LEFT, padx=2)
        tk.Radiobutton(
            method_frame,
            text="Farneback",
            variable=self.current_method,
            value="farneback",
            bg="#2b2b2b",
            fg="white",
            selectcolor="#3c3f41",
            activebackground="#2b2b2b",
            activeforeground="white",
            font=("Segoe UI", 10),
            command=self.on_method_change,
        ).pack(side=tk.LEFT, padx=2)

        # Başlat / Durdur butonları
        self.play_btn = tk.Button(
            control_frame, text="Baslat", command=self.start_playback, **btn_style
        )
        self.play_btn.pack(side=tk.LEFT, padx=4)
        self.stop_btn = tk.Button(
            control_frame, text="Durdur", command=self.stop_playback, **btn_style
        )
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        # Video gösterim alanı
        self.video_label = tk.Label(self.root, bg="#1e1e1e")
        self.video_label.pack(padx=10, pady=10)

        # Alt durum çubuğu
        self.status_var = tk.StringVar(
            value="Bir video secin ve baslatin."
        )
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#3c3f41",
            fg="white",
            font=("Segoe UI", 10),
            anchor="w",
            padx=10,
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Pencere kapanırken kaynakları serbest bırak
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------
    # VIDEO KAYNAĞI YÖNETİMİ
    # ------------------------------------------------------------------
    def select_video(self):
        """Kullanıcıdan video dosyası seçmesini ister."""
        path = filedialog.askopenfilename(
            title="Video dosyasi sec",
            filetypes=[
                ("Video dosyalari", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("Tum dosyalar", "*.*"),
            ],
        )
        if path:
            self._load_video(path)

    def load_sample_video(self):
        """Repo içindeki örnek videoyu yükler."""
        if not os.path.exists(SAMPLE_VIDEO):
            messagebox.showerror(
                "Hata",
                f"Ornek video bulunamadi:\n{SAMPLE_VIDEO}\n\n"
                "Lutfen 'videos/sample.mp4' dosyasinin var oldugundan emin olun "
                "veya 'Video Sec' ile kendi videonuzu secin.",
            )
            return
        self._load_video(SAMPLE_VIDEO)

    def _load_video(self, path):
        """Video dosyasını cv2.VideoCapture ile açar."""
        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Hata", f"Video acilamadi:\n{path}")
            self.cap = None
            return

        self.video_path = path
        self.is_playing = False
        # Takipçileri sıfırla (yeni video için)
        self.lk_tracker.reset()
        self.fb_tracker.reset()

        filename = os.path.basename(path)
        self.status_var.set(f"Yuklendi: {filename}  |  'Baslat' ile oynatin.")

    # ------------------------------------------------------------------
    # OYNATMA KONTROLÜ
    # ------------------------------------------------------------------
    def start_playback(self):
        if self.cap is None:
            messagebox.showwarning("Uyari", "Once bir video secin.")
            return
        if self.is_playing:
            return
        self.is_playing = True
        self._process_next_frame()

    def stop_playback(self):
        self.is_playing = False
        self.status_var.set("Duraklatildi.")

    def on_method_change(self):
        """Yöntem değişince takipçileri sıfırla (önceki state karışmasın)."""
        self.lk_tracker.reset()
        self.fb_tracker.reset()

    # ------------------------------------------------------------------
    # KARE İŞLEME DÖNGÜSÜ
    # ------------------------------------------------------------------
    def _process_next_frame(self):
        """
        Bir kareyi okur, seçili yönteme göre işler ve ekranda gösterir.
        Tkinter'in event döngüsünü tıkamamak için kendini after() ile çağırır.
        """
        if not self.is_playing or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            # Video bitti -> başa sar
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.lk_tracker.reset()
            self.fb_tracker.reset()
            self.status_var.set("Video sona erdi, basa sariliyor...")
            self.root.after(30, self._process_next_frame)
            return

        # Seçili yönteme göre işle
        if self.current_method.get() == "lucas_kanade":
            output, motion, avg_mag, angle = self.lk_tracker.process_frame(frame)
            method_label = "Lucas-Kanade"
        else:
            output, motion, avg_mag, angle = self.fb_tracker.process_frame(frame)
            method_label = "Farneback"

        # Tkinter etiketini güncelle
        photo = cv2_to_tkinter(output, target_width=DISPLAY_WIDTH)
        self.video_label.configure(image=photo)
        self.video_label.image = photo  # garbage collection korunsun

        # Durum çubuğunu güncelle
        motion_text = "HAREKET VAR" if motion else "Sakin"
        unicode_arrow = angle_to_unicode_arrow(angle)
        angle_text = f"{angle:.0f}° {unicode_arrow}" if angle is not None else "—"
        self.status_var.set(
            f"[{method_label}]  Hız: {avg_mag:.2f} px  |  Yön: {angle_text}  |  Durum: {motion_text}"
        )

        # ~30 FPS hedefi (33 ms)
        self.root.after(33, self._process_next_frame)

    # ------------------------------------------------------------------
    def on_close(self):
        """Pencere kapanırken kaynakları temizle."""
        self.is_playing = False
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    # Pencere boyutu (içerik kadar genişlesin)
    root.geometry("780x600")
    app = OpticalFlowApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
