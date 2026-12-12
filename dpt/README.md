# DPT ile Monocular Depth Estimation

Bu uygulamada `Intel/dpt-hybrid-midas` pretrained modeli ile tek bir RGB görüntüden göreceli ters derinlik haritası elde edilir. Model CPU üzerinde çalışır; eğitim veya fine-tuning yapılmaz. Koridor görüntüsü `input.png` olarak projeye dahildir.

| Aşama | Yapılacak İşlemler |
|---|---|
| Proje Altyapısı ve Pretrained DPT Modelinin Hazırlanması | Kütüphanelerin kurulması, model ve image processor'ın yüklenmesi. |
| Görüntünün Model İçin Hazırlanması | Resize, normalization ve tensor dönüşümü. |
| DPT ile Monocular Depth Estimation | Inference ve ham depth tensor'unun elde edilmesi. |
| Depth Map'in Oluşturulması ve Normalizasyonu | Bicubic interpolation ile orijinal boyuta dönüş ve Min-Max normalizasyonu. |
| Depth Estimation Sonuçlarının Görselleştirilmesi | Gri, renkli, karşılaştırmalı ve 3D yüzey çıktıları. |
| İnteraktif Piksel Bazlı Derinlik Analizi | Mouse ile piksel seçimi, skorların incelenmesi ve görselin kaydedilmesi. |

## Proje yapısı

```text
dpt/
├── input.png
├── requirements.txt
├── config.py
├── dpt.py
├── README.md
└── outputs/
    ├── depth_map.npy
    ├── depth_grayscale.png
    ├── depth_colored.png
    ├── depth_comparison.png
    ├── depth_3d_surface.png
    └── depth_point_analysis.png
```

`outputs` dosyaları çalışma sırasında oluşturulur. Son dosya interaktif pencerede en az bir nokta seçilip S tuşuna basıldığında kaydedilir.

## Kurulum

Python 3.11 veya 3.12 önerilir. Komutları proje klasöründe çalıştırın.

```powershell
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Windows CMD:

```cmd
venv\Scripts\activate.bat
```

Pip güncelleme ve CPU PyTorch kurulumu:

```powershell
python -m pip install --upgrade pip
pip install "torch>=2.6,<3" torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Kütüphaneler

| Kütüphane | Görevi |
|---|---|
| torch | Model inference ve bicubic interpolation |
| torchvision | Vision bağımlılıkları |
| transformers | Pretrained DPT modeli ve image processor |
| Pillow | RGB görüntü okuma ve PNG kaydetme |
| numpy | Derinlik dizileri ve normalizasyon |
| matplotlib | 2D, 3D ve interaktif görselleştirme |

## Model

- Checkpoint: `Intel/dpt-hybrid-midas`
- Mimari: DPT-Hybrid (CNN + Vision Transformer)
- Girdi: tek RGB görüntü, 384 × 384
- Çıktı: göreceli ters derinlik değerleri (metre değildir)
- Cihaz: CPU
- Model ağırlıkları ilk çalıştırmada Hugging Face üzerinden indirilir.

Kaynaklar: [Model kartı](https://huggingface.co/Intel/dpt-hybrid-midas) · [DPT API dokümantasyonu](https://huggingface.co/docs/transformers/model_doc/dpt)

## Konfigürasyon

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| MODEL_NAME | Intel/dpt-hybrid-midas | Pretrained checkpoint |
| IMAGE_SIZE | 384 | Modelin kare giriş boyutu; checkpoint ile uyumlu bırakın |
| INPUT_IMAGE | input.png | Girdi dosyası |
| OUTPUT_DIR | outputs | Çıktı klasörü |
| COLORMAP | inferno | Renkli harita paleti |
| SURFACE_MAX_SIZE | 160 | 3D yüzeyde uzun kenar için yaklaşık üst örnek sınırı |
| INTERACTIVE | True | Mouse ile piksel analizi penceresi |

## Uygulama akışı

```mermaid
flowchart TD
    A[input.png] --> B[DPT Image Processor]
    B --> C[Pretrained DPT-Hybrid]
    C --> D[Predicted Depth]
    D --> E[Bicubic Interpolation]
    E --> F[depth_map.npy]
    E --> G[Min-Max Normalization]
    G --> H[Grayscale and Colored Depth Map]
    G --> I[Comparison and 3D Surface]
    G --> J[Interactive Pixel Analysis]
    F --> J
    A --> J
```

## Çalıştırma

```powershell
python dpt.py
```

Model yalnızca bir kez çalışır. Girdi çözünürlüğüne geri dönmek için `F.interpolate` fonksiyonunda bicubic interpolation kullanılır. Ardından Min-Max normalizasyonu uygulanır:

`normalized = (depth - depth.min()) / (depth.max() - depth.min())`

Sabit haritada sıfıra bölme önlenir. Normalizasyon görüntüye özgüdür; farklı görüntüler arasında mutlak mesafe karşılaştırması için kullanılamaz. Yüksek skor genellikle yakın, düşük skor uzak bölgeyi ifade eder. 0.8 değeri 80 cm veya %80 yakınlık anlamına gelmez.

### Tensor boyutları

| Veri | Beklenen boyut | Açıklama |
|---|---|---|
| Original RGB | (1140, 2048, 3) | Paketteki gerçek görüntü |
| Pixel Values | (1, 3, 384, 384) | Model girdi tensor'u |
| Predicted Depth | (1, 384, 384) | Ham model çıktısı |
| Resized Depth | (1140, 2048) | Orijinal çözünürlükte ters derinlik skorları |
| Normalized Depth | (1140, 2048) | 0–1 aralığında görselleştirme değerleri |

Model şekilleri checkpoint'e göre beklenen değerlerdir. Terminalde gerçek çalışma boyutları gösterilir.

## Çıktılar

| Dosya | Açıklama |
|---|---|
| depth_map.npy | Yeniden boyutlandırılmış, normalizasyon öncesi float32 ters derinlik dizisi |
| depth_grayscale.png | 8 bit gri tonlamalı normalize harita |
| depth_colored.png | Inferno paletli RGB derinlik haritası |
| depth_comparison.png | Orijinal görüntü, gri harita, renkli harita ve renk skalası |
| depth_3d_surface.png | X/Y piksel koordinatları ve Z normalize ters derinlik değeri ile yüzey grafiği |
| depth_point_analysis.png | Seçilen noktalar ve skorları içeren iki panelli analiz (S tuşu ile kaydedilir) |

3D yüzey gerçek bir 3D rekonstrüksiyon veya metrik point cloud değildir. Renkli haritada açık renkler yakın, koyu renkler uzak bölgeleri ifade eder.

## İnteraktif piksel analizi

Statik çıktılar kaydedildikten sonra bir Matplotlib penceresi açılır. Program bu pencere açıkken yeni kullanıcı girdisini bekler. Model tekrar çalıştırılmaz.

| Kontrol | İşlev |
|---|---|
| Sol tıklama | Herhangi bir panelde piksel seçer; iki panelde de aynı nokta işaretlenir. |
| R | Bütün noktaları temizler. |
| S | Seçilen noktalarla birlikte analiz görselini kaydeder. |
| Q | Pencereyi kapatır ve programı sonlandırır. |

Grafik penceresi odaktayken tuşları kullanın. GUI desteklemeyen ortamda `INTERACTIVE = False` yapın. Matplotlib için GUI backend (örneğin TkAgg) ve ilgili sistem bileşenleri gerekebilir.

### Test önerileri

1. Soldaki büyük saksıyı seçin.
2. Orta mesafedeki bir koltuğu seçin.
3. Koridorun sonundaki bir bölgeyi seçin.
4. Zeminde yakın ve uzak iki noktayı seçerek geçişi inceleyin.
5. Cam yüzeylerde yansımaların etkisini gözlemleyin.
6. S ile analiz görselini kaydedin.

Örnek terminal çıktısı (skorlar temsilidir):

```text
========== MODEL INPUT ==========
Original Image Size: (2048, 1140)
Pixel Values Shape: (1, 3, 384, 384)

========== RAW MODEL OUTPUT ==========
Predicted Depth Shape: (1, 384, 384)

========== DEPTH MAP ==========
Resized Depth Shape: (1140, 2048)
Normalized Min / Max: 0.0000 / 1.0000

========== INTERACTIVE DEPTH ANALYSIS ==========
Left click: select | R: reset | S: save | Q: quit
Point 1 | X: 310 | Y: 820 | Raw: 12.5000 | Relative Inverse Depth: 0.9100
```

Gerçek skorlar model inference sonucuna bağlıdır. Ground-truth derinlik verisi olmadığı için metrik doğruluk değerlendirmesi yapılmaz.

## Test durumu

Python sözdizimi, tensor yeniden boyutlandırma, normalizasyon, statik grafik kaydetme ve interaktif olay işleme temsili sayısal veriler ile kontrol edilmiştir. Bu paket oluşturulurken pretrained model indirilerek gerçek inference çalıştırılmamıştır. Gerçek sonuç görselleri ilk çalıştırmada oluşturulacaktır.
