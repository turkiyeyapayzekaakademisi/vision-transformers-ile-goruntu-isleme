# SegFormer ile Semantic Segmentation

Bu projede Cityscapes veri seti üzerinde önceden eğitilmiş SegFormer-B0 modeli kullanılarak bir şehir içi trafik görüntüsünde piksel bazında sınıflandırma gerçekleştirilmektedir. Yol, kaldırım, bina, araç, insan ve diğer semantik sınıflar farklı renklerle gösterilir; her sınıfın görüntü içerisindeki piksel oranı hesaplanır.

Model eğitimi veya fine-tuning yapılmaz. Tüm işlemler CPU üzerinde gerçekleştirilir.

## Eğitim ve Uygulama Aşamaları

| Aşama | Yapılacak İşlemler |
|---|---|
| **Proje Altyapısı ve Pretrained SegFormer Modelinin Hazırlanması** | Gerekli kütüphaneler kurulur, pretrained SegFormer-B0 modeli ve image processor yüklenir. |
| **Görüntünün Model İçin Hazırlanması** | Girdi görüntüsü RGB formatında okunur, yeniden boyutlandırılır ve tensor formatına dönüştürülür. |
| **SegFormer ile Semantic Segmentation** | Inference gerçekleştirilerek 19 semantik sınıfa ait ham piksel skorları elde edilir. |
| **Segmentation Mask'in Oluşturulması** | Logits orijinal görüntü boyutuna dönüştürülür, argmax ile sınıf ID'leri belirlenir ve renk paleti uygulanır. |
| **Segmentation Sonuçlarının Görselleştirilmesi ve Piksel Bazlı Sınıf Analizi** | Renkli maske, overlay, karşılaştırma görseli ve sınıf dağılımı grafiği oluşturulur. |

## Proje Akışı

```mermaid
flowchart TD
    A[input.png] --> B[Image Processor]
    B --> C[SegFormer-B0]
    C --> D[Segmentation Logits]
    D --> E[Bilinear Interpolation]
    E --> F[Argmax - Sınıf ID Maskesi]
    F --> G[Cityscapes Renk Paleti]
    G --> H[Renkli Segmentation Mask]
    A --> I[Segmentation Overlay]
    H --> I
    A --> J[Karşılaştırma Görseli]
    H --> J
    I --> J
    F --> K[Piksel Bazlı Sınıf Dağılımı]
```

## Proje Dosya Yapısı

```text
segformer/
├── input.png
├── requirements.txt
├── config.py
├── segformer.py
├── README.md
└── outputs/
    ├── segmentation_mask.png
    ├── segmentation_overlay.png
    ├── segmentation_comparison.png
    └── class_distribution.png
```

| Dosya | Açıklama |
|---|---|
| `input.png` | Semantic segmentation uygulanacak trafik görüntüsü. |
| `requirements.txt` | Python kütüphaneleri. |
| `config.py` | Model, görüntü boyutu, overlay ve renk paleti ayarları. |
| `segformer.py` | Model yükleme, inference, maske oluşturma ve sonuç analizi. |
| `outputs/` | Program çalıştırıldığında oluşturulan çıktı dosyaları. |

## Sanal Ortam ve Kurulum

Proje klasörüne girin:

```bash
cd segformer
```

Sanal ortam oluşturun:

```bash
python -m venv venv
```

Windows üzerinde aktifleştirin (CMD):

```bat
venv\Scripts\activate
```

Pip'i güncelleyin:

```bash
python -m pip install --upgrade pip
```

### requirements.txt

```txt
# SegFormer modelini çalıştırmak ve tensor işlemlerini yapmak için kullanılır.
torch

# Görüntü dönüşümleri ve vision model bağımlılıkları için kullanılır.
torchvision

# Pretrained SegFormer modelini ve image processor'ı yüklemek için kullanılır.
transformers>=5.0.0,<6.0.0

# Görüntü dosyalarını okumak ve kaydetmek için kullanılır.
Pillow

# Piksel bazlı sınıf maskesi ve alan hesaplamaları için kullanılır.
numpy

# Segmentation sonuçlarını ve sınıf dağılımlarını görselleştirmek için kullanılır.
matplotlib
```

Kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

## Kullanılan Model ve Girdi Görüntüsü

- **Model:** [nvidia/segformer-b0-finetuned-cityscapes-1024-1024](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)
- **Encoder:** Mix Transformer (MiT-B0)
- **Decoder:** Lightweight MLP Decoder
- **Sınıf sayısı:** 19
- **Model giriş boyutu:** 1024 × 1024
- **Device:** CPU
- **Training / Fine-tuning:** Yok

`input.png` dosyası proje klasöründe bulunmalıdır. Bu projede yol, kaldırım, otomobil, otobüs, bisikletli, yaya, trafik lambası, bina, bitki örtüsü ve gökyüzü içeren bir trafik görüntüsü kullanılır.

## Proje Parametreleri

Ayarlar `config.py` dosyasında tanımlanır.

```python
MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
IMAGE_SIZE = 1024
INPUT_IMAGE = "input.png"
OVERLAY_ALPHA = 0.50
OUTPUT_DIR = "outputs"
```

| Parametre | Açıklama |
|---|---|
| `MODEL_NAME` | Kullanılacak pretrained model. |
| `IMAGE_SIZE` | Modele gönderilecek görüntünün genişliği ve yüksekliği. |
| `INPUT_IMAGE` | Girdi görüntüsünün dosya yolu. |
| `OVERLAY_ALPHA` | Renkli maskenin overlay üzerindeki ağırlığı. |
| `OUTPUT_DIR` | Çıktı klasörü. |
| `COLOR_PALETTE` | Cityscapes sınıf ID'lerine karşılık gelen RGB renkleri. |

CPU üzerinde daha hızlı inference için `IMAGE_SIZE` değeri 512 olarak değiştirilebilir; tahmin kalitesi değişebilir.

## Projenin Çalıştırılması

`input.png`, `config.py` ve `segformer.py` dosyalarının `segformer` klasöründe bulunduğundan emin olun.

```bash
python segformer.py
```

İlk çalıştırmada model ağırlıkları Hugging Face üzerinden indirilir. Program `outputs` klasörünü otomatik oluşturur.

## Model Girdileri ve Çıktıları

Aşağıdaki tensor boyutları 1024 × 1024 model girişi ve H × W boyutundaki orijinal görüntü için verilmiştir.

| Tensor | Boyut | Açıklama |
|---|---|---|
| Pixel Values | `(1, 3, 1024, 1024)` | Modele gönderilen RGB görüntü tensor'u. |
| Logits | `(1, 19, 256, 256)` | Her konum için 19 sınıfa ait ham skorlar. |
| Upsampled Logits | `(1, 19, H, W)` | Orijinal görüntü boyutuna taşınan sınıf skorları. |
| Segmentation Mask | `(H, W)` | Her piksel için argmax ile seçilen sınıf ID'si. |
| Colored Mask | `(H, W, 3)` | Sınıf ID'lerinin RGB renklerine dönüştürülmüş hali. |

En yüksek skora sahip sınıfı seçmek için `argmax(dim=1)` kullanılır; ayrıca softmax uygulamak gerekmez.

## Örnek Terminal Çıktısı

```text
========== MODEL ==========
Model: nvidia/segformer-b0-finetuned-cityscapes-1024-1024
Device: CPU
Number of Classes: 19
Encoder Stages: 4
Hidden Sizes: [32, 64, 160, 256]

========== MODEL INPUT ==========
Image: input.png
Original Image Size: (1648, 928)
Pixel Values Shape: (1, 3, 1024, 1024)

========== RAW MODEL OUTPUT ==========
Logits Shape: (1, 19, 256, 256)

========== SEGMENTATION MASK ==========
Upsampled Logits Shape: (1, 19, 928, 1648)
Segmentation Mask Shape: (928, 1648)
Colored Mask Shape: (928, 1648, 3)

========== CLASS DISTRIBUTION ==========
...

========== PROJECT COMPLETED ==========
Segmentation Mask: outputs/segmentation_mask.png
Segmentation Overlay: outputs/segmentation_overlay.png
Segmentation Comparison: outputs/segmentation_comparison.png
Class Distribution: outputs/class_distribution.png
```

Görüntüye ve model ayarlarına göre tensor boyutları ve sınıf dağılımları değişebilir.

## Proje Çıktıları

| Çıktı dosyası | Açıklama |
|---|---|
| `segmentation_mask.png` | Renkli sınıf maskesi. |
| `segmentation_overlay.png` | Orijinal görüntü ve maskenin birleşimi. |
| `segmentation_comparison.png` | Orijinal görüntü, maske, overlay ve renk açıklamaları. |
| `class_distribution.png` | Tahmin edilen sınıfların piksel yüzdeleri. |

## Sonuçların Değerlendirilmesi

Piksel oranı, ilgili sınıfa atanan piksel sayısının toplam piksel sayısına bölünmesi ve 100 ile çarpılmasıyla hesaplanır. Bu oran nesne sayısını veya gerçek fiziksel alanı ifade etmez.

Ground-truth segmentation mask bulunmadığı için pixel accuracy veya mIoU hesaplanmaz. Proje, pretrained SegFormer modelinin çıktılarının incelenmesine ve görselleştirilmesine odaklanır. Kod bu girdi üzerinde henüz çalıştırılarak doğrulanmamıştır.
