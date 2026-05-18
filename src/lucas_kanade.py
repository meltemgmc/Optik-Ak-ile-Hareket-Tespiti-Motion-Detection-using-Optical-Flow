"""
lucas_kanade.py
---------------
Lucas-Kanade Sparse (Seyrek) Optik Akış uygulaması.

Yöntem:
    1. Shi-Tomasi köşe dedektörü ile takip edilecek "iyi noktalar" bulunur
       (cv2.goodFeaturesToTrack).
    2. Pyramidal Lucas-Kanade algoritması ile bu noktaların ardışık karelerdeki
       konumları bulunur (cv2.calcOpticalFlowPyrLK).
    3. Eski ve yeni konumlar arasındaki çizgiler hareket vektörünü oluşturur.

Avantaj : Çok hızlı, gerçek zamanlı, az kaynak.
Dezavantaj: Sadece köşe gibi belirgin noktalarda çalışır, dense bilgi yok.
"""

import cv2
import numpy as np

from utils import calculate_motion_stats, angle_to_arrow, draw_info_overlay


# Shi-Tomasi köşe dedektörü parametreleri
FEATURE_PARAMS = dict(
    maxCorners=200,       # Maksimum köşe sayısı
    qualityLevel=0.05,    # Minimum kabul edilen köşe kalitesi (dusuk = daha cok nokta)
    minDistance=10,       # Köşeler arası minimum mesafe (piksel)
    blockSize=7,          # Köşe hesaplaması için blok boyutu
)

# Lucas-Kanade parametreleri
LK_PARAMS = dict(
    winSize=(15, 15),     # Arama penceresi boyutu
    maxLevel=2,           # Pyramid seviyesi (multi-scale takip)
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


class LucasKanadeTracker:
    """Lucas-Kanade tabanlı seyrek optik akış takipçisi."""

    def __init__(self, motion_threshold=2.0):
        """
        Args:
            motion_threshold: float - Bu değerin üstündeki ortalama hız
                              "hareket var" olarak yorumlanır.
        """
        self.motion_threshold = motion_threshold
        self.prev_gray = None              # Önceki karenin gri tonlu hali
        self.prev_points = None            # Takip edilen noktalar
        self.trail_mask = None             # Çizgi izlerini biriktirdiğimiz maske
        self.colors = np.random.randint(0, 255, (100, 3))  # Her nokta için rastgele renk
        self.frames_since_redetect = 0     # Yeniden tespit için sayaç

    def reset(self):
        """Takipçiyi sıfırlar (yeni video başlangıcında çağrılır)."""
        self.prev_gray = None
        self.prev_points = None
        self.trail_mask = None
        self.frames_since_redetect = 0

    def process_frame(self, frame):
        """
        Bir kareyi işler ve görselleştirilmiş çıktı + istatistikleri döner.

        Args:
            frame: BGR formatında numpy array (kare)

        Returns:
            (output_frame, motion_detected, avg_magnitude, dominant_angle)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # İlk kare ya da sıfırlanmış durum: noktaları tespit et
        if self.prev_gray is None or self.prev_points is None:
            self.prev_gray = gray
            self.prev_points = cv2.goodFeaturesToTrack(gray, mask=None, **FEATURE_PARAMS)
            self.trail_mask = np.zeros_like(frame)
            return frame.copy(), False, 0.0, None

        # Optik akışı hesapla: önceki noktaların yeni karedeki konumları
        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_points, None, **LK_PARAMS
        )

        # Başarılı şekilde takip edilen noktalar
        if new_points is None or status is None:
            # Takip kaybedildi, yeniden tespit et
            self.prev_gray = gray
            self.prev_points = cv2.goodFeaturesToTrack(gray, mask=None, **FEATURE_PARAMS)
            self.trail_mask = np.zeros_like(frame)
            return frame.copy(), False, 0.0, None

        good_new = new_points[status.flatten() == 1]
        good_old = self.prev_points[status.flatten() == 1]

        # Hareket vektörlerini çıkar - shape (N, 2) olarak garanti et
        flow_vectors = (good_new - good_old).reshape(-1, 2)
        avg_magnitude, dominant_angle = calculate_motion_stats(flow_vectors)

        # "Hareket var mi?" karari icin: anlamli hareket eden noktalarin orani
        # ya da en hizli hareket eden noktalarin hizi.
        # LK arkaplandaki sabit kose noktalarini takip edebildiginden,
        # ortalamadan ziyade hareket eden nokta varligi onemli.
        if len(flow_vectors) > 0:
            magnitudes = np.sqrt(flow_vectors[:, 0] ** 2 + flow_vectors[:, 1] ** 2)
            # En hizli noktalardan birinin (90'inci yuzdelik) hizina bak
            # Sabit arkaplanda bircok nokta sifirken, hareket eden nesnedeki
            # birkac nokta yuksek hiz gosterirse "hareket var" deriz.
            high_percentile_speed = float(np.percentile(magnitudes, 90))
            motion_detected = high_percentile_speed > self.motion_threshold
        else:
            motion_detected = False

        # Görselleştirme: çizgiler ve noktalar
        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel().astype(int)
            c, d = old.ravel().astype(int)
            color = self.colors[i % len(self.colors)].tolist()
            self.trail_mask = cv2.line(self.trail_mask, (a, b), (c, d), color, 2)
            frame = cv2.circle(frame, (a, b), 4, color, -1)

        # Çizgi izlerinin tonu zamanla soluklaşsın (eski izler kaybolsun)
        self.trail_mask = (self.trail_mask * 0.9).astype(np.uint8)

        output = cv2.add(frame, self.trail_mask)

        # Bilgi panelini bas
        arrow = angle_to_arrow(dominant_angle)
        output = draw_info_overlay(
            output, "Lucas-Kanade", avg_magnitude, arrow, motion_detected
        )

        # Bir sonraki adım için hazırlık
        self.prev_gray = gray.copy()
        self.prev_points = good_new.reshape(-1, 1, 2)

        # Periyodik olarak noktaları yenile (kaybolan/sahne değişen durumlar için)
        # 15 karede bir = yarim saniye (30 fps videoda) - yeni nesneler/hareketler farkedilsin
        self.frames_since_redetect += 1
        if self.frames_since_redetect >= 15 or len(good_new) < 10:
            self.prev_points = cv2.goodFeaturesToTrack(gray, mask=None, **FEATURE_PARAMS)
            self.trail_mask = np.zeros_like(frame)
            self.frames_since_redetect = 0

        return output, motion_detected, avg_magnitude, dominant_angle
