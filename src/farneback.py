"""
farneback.py
------------
Farneback Dense (Yoğun) Optik Akış uygulaması.

Yöntem:
    Görüntüdeki HER piksel için hareket vektörü hesaplar. Her piksel etrafındaki
    komşuluk iki değişkenli polinom ile yaklaşıklanır ve bu polinomun
    katsayılarındaki değişimden hareket vektörü çıkarılır
    (Gunnar Farneback, 2003).

Görselleştirme:
    Hareket alanı HSV renk uzayında gösterilir:
        - Hue (renk tonu)        = hareket yönü (açı)
        - Saturation (doygunluk) = sabit (255, max)
        - Value (parlaklık)      = hareket büyüklüğü (hız)
    Bu sayede tek bir görüntüde hem yön hem hız okunabilir.

Avantaj : Tüm sahne için zengin hareket bilgisi, sınırlar belirgin görünür.
Dezavantaj: Hesaplama maliyeti yüksektir (LK'ya göre yavaş).
"""

import cv2
import numpy as np

from utils import calculate_motion_stats, angle_to_arrow, draw_info_overlay


# Farneback algoritması parametreleri (OpenCV varsayılanları + ayarlamalar)
FARNEBACK_PARAMS = dict(
    pyr_scale=0.5,    # Piramit ölçeği (her seviyede %50 küçültme)
    levels=3,         # Piramit seviyesi sayısı
    winsize=15,       # Ortalama alma penceresi
    iterations=3,     # Her seviyedeki iterasyon sayısı
    poly_n=5,         # Polinom genişleme komşuluğu (5 veya 7)
    poly_sigma=1.2,   # Gauss yumuşatma standart sapması
    flags=0,
)


class FarnebackTracker:
    """Farneback tabanlı yoğun optik akış takipçisi."""

    def __init__(self, motion_threshold=1.5):
        """
        Args:
            motion_threshold: float - Bu değerin üstündeki ortalama hız
                              "hareket var" olarak yorumlanır.
        """
        self.motion_threshold = motion_threshold
        self.prev_gray = None
        # HSV görselleştirme için sabit doygunluk kanalı
        self._hsv_template = None

    def reset(self):
        """Takipçiyi sıfırlar."""
        self.prev_gray = None
        self._hsv_template = None

    def process_frame(self, frame):
        """
        Bir kareyi işler ve görselleştirilmiş çıktı + istatistikleri döner.

        Args:
            frame: BGR formatında numpy array (kare)

        Returns:
            (output_frame, motion_detected, avg_magnitude, dominant_angle)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # İlk kare için hazırlık
        if self.prev_gray is None:
            self.prev_gray = gray
            self._hsv_template = np.zeros_like(frame)
            self._hsv_template[..., 1] = 255  # Saturation tam (renkler canlı)
            return frame.copy(), False, 0.0, None

        # Yoğun optik akışı hesapla
        # Çıktı: (H, W, 2) shape, her piksel için (dx, dy) vektörü
        flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, **FARNEBACK_PARAMS)

        # Kartezyen (dx, dy) -> Polar (büyüklük, açı)
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # HSV görselleştirme
        hsv = self._hsv_template.copy()
        # Hue 0-179 (OpenCV'de) - radyandaki açıyı 0-179'a normalize et
        hsv[..., 0] = (angle * 180 / np.pi / 2).astype(np.uint8)
        # Value: büyüklüğü 0-255 aralığına ölçekle
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        flow_visualization = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Orijinal kare ile akış görselleştirmesini karıştır (yarı saydam overlay)
        output = cv2.addWeighted(frame, 0.5, flow_visualization, 0.5, 0)

        # İstatistikler için akışı (N, 2) formuna düzleştir
        # Performans için her 10. piksele bak (alt-örnekleme), yeterli temsil eder
        flow_subsampled = flow[::10, ::10].reshape(-1, 2)
        avg_magnitude, dominant_angle = calculate_motion_stats(flow_subsampled)

        # Farneback dense oldugu icin tum pikseller sabitse ortalama cok dusuk cikar.
        # "Hareket var mi?" karari icin: anlamli hareket gosteren piksellerin ORANI'na bak.
        # Eger karenin %2'sinden fazlasi 1.5px+ hareket ediyorsa "hareket var" diyoruz.
        moving_pixel_ratio = float(np.mean(magnitude > 1.5))
        motion_detected = moving_pixel_ratio > 0.02 or avg_magnitude > self.motion_threshold

        # Bilgi paneli
        arrow = angle_to_arrow(dominant_angle)
        output = draw_info_overlay(
            output, "Farneback", avg_magnitude, arrow, motion_detected
        )

        # Bir sonraki adıma hazırlık
        self.prev_gray = gray

        return output, motion_detected, avg_magnitude, dominant_angle
