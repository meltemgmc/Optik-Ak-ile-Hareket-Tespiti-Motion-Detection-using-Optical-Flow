"""
utils.py
--------
Optik akış uygulaması için yardımcı fonksiyonlar.
- Hareket büyüklüğü ve yön hesaplama
- Yön sembolünü belirleme (ok karakteri)
- OpenCV görüntüsünü Tkinter'a uygun formata çevirme
"""

import cv2
import numpy as np
from PIL import Image
# ImageTk Tkinter'a bagli - sadece cv2_to_tkinter icinde lazy import edilir.


def calculate_motion_stats(flow_vectors):
    """
    Optik akış vektörlerinden ortalama hız (büyüklük) ve baskın yönü hesaplar.

    Args:
        flow_vectors: (N, 2) şeklinde numpy array - her satır (dx, dy) vektörü.
                      Boş array da gelebilir.

    Returns:
        (avg_magnitude, dominant_angle_degrees)
        avg_magnitude: float - piksel cinsinden ortalama yer değiştirme
        dominant_angle_degrees: float - 0-360 derece arası baskın yön (yoksa None)
    """
    if flow_vectors is None or len(flow_vectors) == 0:
        return 0.0, None

    # Her vektörün büyüklüğü: sqrt(dx^2 + dy^2)
    magnitudes = np.sqrt(flow_vectors[:, 0] ** 2 + flow_vectors[:, 1] ** 2)
    avg_magnitude = float(np.mean(magnitudes))

    # Sadece anlamlı hareket gösteren vektörlerden açı hesapla (gürültüyü ele)
    significant_mask = magnitudes > 1.0
    if not np.any(significant_mask):
        return avg_magnitude, None

    significant_vectors = flow_vectors[significant_mask]
    # arctan2: -pi ile +pi arası, dereceye çevirip 0-360 yap
    angles = np.arctan2(significant_vectors[:, 1], significant_vectors[:, 0])
    angles_deg = np.degrees(angles) % 360

    # Açıları histogramla: en baskın bin'i bul (8 yön)
    hist, bin_edges = np.histogram(angles_deg, bins=8, range=(0, 360))
    dominant_bin = np.argmax(hist)
    dominant_angle = (bin_edges[dominant_bin] + bin_edges[dominant_bin + 1]) / 2

    return avg_magnitude, float(dominant_angle)


def angle_to_arrow(angle_degrees):
    """
    Açı değerini ok sembolüne çevirir (kullanıcı dostu görselleştirme).

    Görüntü koordinat sisteminde y aşağıya doğru artar, bu yüzden
    açı yönlerini ona göre yorumluyoruz:
    0°   -> sağa  (->)
    90°  -> aşağı (DOWN)
    180° -> sola  (<-)
    270° -> yukarı (UP)

    OpenCV varsayilan fontu Unicode oklari desteklemediginden ASCII kullanilir.
    Tkinter durum cubugunda istersek Unicode kullanilabilir.
    """
    if angle_degrees is None:
        return "--"

    # ASCII oklar (OpenCV overlay icin guvenli)
    arrows = ["->", "v\\", "v", "/v", "<-", "/^", "^", "^\\"]
    # 8 yöne böl: her yön 45° genişlikte
    index = int(((angle_degrees + 22.5) % 360) / 45)
    return arrows[index]


def angle_to_unicode_arrow(angle_degrees):
    """Tkinter ve dosya icikleri icin Unicode ok karakterleri."""
    if angle_degrees is None:
        return "—"
    arrows = ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"]
    index = int(((angle_degrees + 22.5) % 360) / 45)
    return arrows[index]


def cv2_to_tkinter(cv_image, target_width=None):
    """
    OpenCV BGR görüntüsünü Tkinter'da gösterilebilir PhotoImage'e çevirir.

    Args:
        cv_image: numpy array (BGR formatında)
        target_width: int - hedef genişlik (oran korunur), None ise dokunma

    Returns:
        ImageTk.PhotoImage objesi
    """
    # Lazy import: Tkinter sadece GUI calistirilirken gerekli
    from PIL import ImageTk

    # BGR -> RGB
    rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

    # Yeniden boyutlandırma (opsiyonel)
    if target_width is not None:
        h, w = rgb_image.shape[:2]
        ratio = target_width / w
        new_h = int(h * ratio)
        rgb_image = cv2.resize(rgb_image, (target_width, new_h))

    pil_image = Image.fromarray(rgb_image)
    return ImageTk.PhotoImage(pil_image)


def draw_info_overlay(frame, method_name, avg_magnitude, arrow_symbol, motion_detected):
    """
    Görüntü üzerine bilgi paneli çizer (yöntem adı, hız, yön, hareket durumu).
    """
    h, w = frame.shape[:2]

    # Yarı saydam üst panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Yöntem adı
    cv2.putText(
        frame,
        f"Yontem: {method_name}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    # Hız ve yön
    cv2.putText(
        frame,
        f"Ort. Hiz: {avg_magnitude:.2f} px/frame  |  Yon: {arrow_symbol}",
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    # Alt bilgi: hareket var mı?
    if motion_detected:
        # Kırmızı uyarı kutusu
        cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 200), -1)
        cv2.putText(
            frame,
            "HAREKET TESPIT EDILDI!",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
    else:
        cv2.rectangle(frame, (0, h - 50), (w, h), (50, 100, 50), -1)
        cv2.putText(
            frame,
            "Sahne sakin",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return frame
