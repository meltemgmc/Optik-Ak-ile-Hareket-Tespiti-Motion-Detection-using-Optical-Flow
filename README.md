# Optik Akış ile Hareket Tespiti / Motion Detection using Optical Flow

*Yöntem: Lucas-Kanade & Farneback Optical Flow*

[Türkçe](#türkçe) | [English](#english)

![Lucas-Kanade Demo](screenshots/lucas_kanade_demo.png)
![Farneback Demo](screenshots/farneback_demo.png)

## Türkçe

### Proje Hakkında

Bu proje, video kaynaklarından **hareket tespit etme**, hareketin **yönünü** ve **hızını** belirleme amacıyla iki klasik **optik akış** algoritmasını uygular ve karşılaştırır:

| Yöntem | Tür | Çıktı |
|---|---|---|
| **Lucas-Kanade** | Sparse (seyrek) | Belirli ilgi noktalarının hareket vektörleri |
| **Farneback** | Dense (yoğun) | Tüm piksellerin hareket alanı (HSV görselleştirme) |

Uygulama, **Tkinter** tabanlı basit bir grafik arayüze sahiptir. Kullanıcı bir video dosyası seçip her iki algoritma arasında geçiş yapabilir; ortalama hız, baskın hareket yönü ve "hareket var/yok" bilgisi anlık olarak gösterilir.

### Kullanılan Teknolojiler

- **Python 3.9+**
- **OpenCV** (`opencv-python` 4.8+) — optik akış algoritmaları, video I/O
- **NumPy** — vektör hesaplamaları
- **Pillow** — OpenCV görüntülerinin Tkinter'a aktarılması
- **Tkinter** — grafik arayüz (Python ile birlikte gelir)

### Proje Yapısı

```
optical-flow-motion-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── main.py             # Tkinter GUI — uygulamanın giriş noktası
│   ├── lucas_kanade.py     # Lucas-Kanade sparse optik akış modülü
│   ├── farneback.py        # Farneback dense optik akış modülü
│   └── utils.py            # Yardımcı fonksiyonlar (görselleştirme, istatistik)
├── videos/
│   └── sample.mp4          # Test için örnek video
└── screenshots/            # Demo ekran görüntüleri

   
```

### 🚀 Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonlayın
git clone <repo-url>
cd optical-flow-motion-detection

# 2. Sanal ortam (opsiyonel ama önerilir)
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 3. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 4. Uygulamayı başlatın
cd src
python main.py
```

### Kullanım

1. Pencere açıldığında **"Örnek Video"** butonuna tıklayarak repodaki test videosunu yükleyin (veya **"Video Seç"** ile kendi videonuzu seçin).
2. **Yöntem** olarak `Lucas-Kanade` veya `Farneback` seçin.
3. **"Başlat"** butonuna basın — alt durum çubuğunda anlık hız, yön ve hareket durumu görünecektir.
4. Yöntemler arası geçiş için radyo butonlarını kullanın.
5. **"Durdur"** ile oynatmayı duraklatabilirsiniz.

### Teorik Temel

**Optik akış (Optical Flow)**, ardışık iki video karesi arasındaki piksellerin görünür hareketini tanımlayan vektör alanıdır. Temel optik akış kısıtlama denklemi:

$$I_x \cdot u + I_y \cdot v + I_t = 0$$

Bu denklem tek başına çözülemez (aperture problem). Lucas-Kanade ve Farneback, farklı varsayımlarla bu denklemi çözen iki temel yaklaşımdır. Detaylar için `docs/report.pdf` belgesine bakınız.

### Sonuçlar

- **Lucas-Kanade**: ~30 FPS gerçek zamanlı çalışır; köşe noktalarındaki belirgin hareketleri yüksek doğrulukla takip eder.
- **Farneback**: ~10-15 FPS; tüm sahnenin hareket haritasını verir, hareket sınırları belirgin görünür.


## English

### About

This project implements and compares two classical **optical flow** algorithms for **motion detection**, **direction**, and **velocity estimation** from video sources:

| Method | Type | Output |
|---|---|---|
| **Lucas-Kanade** | Sparse | Motion vectors of selected feature points |
| **Farneback** | Dense | Per-pixel motion field (HSV visualization) |

The application provides a simple **Tkinter** GUI. Users can load a video file and switch between algorithms in real time; average velocity, dominant direction, and motion-detection status are shown live.

### Tech Stack

- **Python 3.9+**, **OpenCV 4.8+**, **NumPy**, **Pillow**, **Tkinter**

### Quick Start

```bash
git clone <repo-url>
cd optical-flow-motion-detection
pip install -r requirements.txt
cd src && python main.py
```

### References

- Lucas, B. D., & Kanade, T. (1981). *An Iterative Image Registration Technique with an Application to Stereo Vision*.
- Farnebäck, G. (2003). *Two-Frame Motion Estimation Based on Polynomial Expansion*. SCIA.
- OpenCV Documentation — Optical Flow tutorials.

---

## Lisans / License

Bu proje akademik amaçlıdır. / This project is for academic purposes.