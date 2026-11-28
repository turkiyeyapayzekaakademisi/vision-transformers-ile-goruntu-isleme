# RT-DETR ile Gerçek Zamanlı Nesne Tespiti

Bu projede COCO veri seti üzerinde önceden eğitilmiş **RT-DETR-R18 (Real-Time DEtection TRansformer)** modeli kullanılarak trafik videosu üzerinde kare bazlı nesne tespiti gerçekleştirilmektedir.

Tespit edilen nesnelerin bounding box, sınıf ve confidence bilgileri video üzerine çizilir. Ayrıca inference süresi, FPS ve uçtan uca işleme performansı ölçülür. Projede eğitim veya fine-tuning yapılmaz; tüm işlemler CPU üzerinde gerçekleştirilir.

## Eğitim ve Uygulama Aşamaları

Proje aşağıdaki uygulama aşamalarından oluşur. Bu aşamalar kod içerisindeki bölüm başlıklarıyla uyumludur.

| Aşama | Yapılacak İşlem |
|---|---|
| **Trafik Videosunu ve RT-DETR Modelini Hazırlama** | Pretrained model ve image processor yüklenir; VideoCapture ve VideoWriter hazırlanır. |
| **OpenCV ile Video Karelerinin İşlenmesi** | Video kareleri sırayla okunur, BGR formatından RGB formatına dönüştürülür ve modele uygun tensor hazırlanır. |
| **RT-DETR ile Nesne Tespiti, Inference Süresi ve FPS Hesaplama** | Inference gerçekleştirilir, post-processing ile sınıf, confidence ve bounding box sonuçları alınır; süre ve FPS hesaplanır. |
| **Detection Sonuçlarının Görselleştirilmesi ve Video Olarak Kaydedilmesi** | Detection ve performans bilgileri kare üzerine çizilir ve işlenen kare çıktı videosuna eklenir. |
| **RT-DETR Performans Analizi ve FPS Grafiklerinin Oluşturulması** | Ortalama inference süresi, Detection FPS ve End-to-End FPS hesaplanır; performans grafikleri kaydedilir. |

## 1. Sanal Ortam ve Kütüphane Kurulumu

Proje klasöründe sanal ortam oluşturun:

```bash
python -m venv venv
```

Windows üzerinde sanal ortamı aktifleştirin:

```bash
venv\Scripts\activate
```

`requirements.txt` dosyasının içeriği:

```txt
# RT-DETR modelini çalıştırmak ve tensor işlemlerini gerçekleştirmek için kullanılır.
torch

# Görüntü dönüşümleri ve vision model bağımlılıkları için kullanılır.
torchvision

# Pretrained RT-DETR modelini ve image processor'ı yüklemek için kullanılır.
transformers>=5.0.0

# Video okuma, görüntü işleme, bounding box çizme ve video kaydetme için kullanılır.
opencv-python

# Görüntü işleme ve image processor bağımlılıkları için kullanılır.
Pillow

# Inference süresi ve FPS grafiklerini oluşturmak için kullanılır.
matplotlib
```

Kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

## 2. Proje Yapısı

```text
rt-detr-project/
├── input.mp4
├── requirements.txt
├── config.py
├── rt_detr.py
└── outputs/
    ├── rt_detr_detection.mp4
    └── rt_detr_performance.png
```

| Dosya | Görevi |
|---|---|
| `input.mp4` | Nesne tespiti yapılacak trafik videosu. |
| `requirements.txt` | Proje bağımlılıkları. |
| `config.py` | Model, görüntü boyutu, threshold ve dosya yolu ayarları. |
| `rt_detr.py` | Video işleme, nesne tespiti, görselleştirme ve performans analizi. |
| `outputs/` | Program çalıştırıldığında oluşturulan çıktı klasörü. |

## 3. Kullanılan Model ve Girdi Videosu

| Özellik | Değer |
|---|---|
| Model | `PekingU/rtdetr_r18vd` |
| Backbone | ResNet-18 |
| Pretraining veri seti | COCO |
| Object Query | 300 |
| Model giriş boyutu | 640 × 640 |
| Confidence Threshold | 0.50 |
| Çalışma ortamı | CPU |
| Training / Fine-tuning | Yok |

Model ve image processor ilk çalıştırmada Hugging Face üzerinden indirilir; bunun için internet bağlantısı gerekir.

Girdi olarak yaklaşık 20–30 saniyelik, araçların ve yayaların bulunduğu bir trafik videosu kullanılır. Video, proje klasörüne `input.mp4` adıyla eklenmelidir. Video üzerinde önceden çizilmiş detection kutularının bulunmaması tercih edilir.

## 4. Proje Parametreleri

`config.py` dosyasındaki parametreler:

```python
# Pretrained RT-DETR ResNet-18 modeli.
MODEL_NAME = "PekingU/rtdetr_r18vd"

# Model giriş görüntüsünün genişliği ve yüksekliği.
IMAGE_SIZE = 640

# Minimum nesne tespit güven skoru.
CONFIDENCE_THRESHOLD = 0.50

# Girdi videosunun dosya yolu.
INPUT_VIDEO = "input.mp4"

# Nesne tespiti videosunun dosya yolu.
OUTPUT_VIDEO = "outputs/rt_detr_detection.mp4"

# Çıktı klasörü.
OUTPUT_DIR = "outputs"

# Performans grafiğinin dosya yolu.
PERFORMANCE_PLOT = "outputs/rt_detr_performance.png"
```

## 5. Proje Akışı

```mermaid
flowchart TD
    A[Trafik videosunu ve RT-DETR modelini hazırlama] --> B[OpenCV ile sıradaki kareyi okuma]
    B --> C{Kare var mı?}
    C -->|Evet| D[BGR - RGB dönüşümü ve preprocessing]
    D --> E[RT-DETR inference ve post-processing]
    E --> F[Inference süresi ve Detection FPS hesaplama]
    F --> G[Bounding box, sınıf, confidence ve FPS çizimi]
    G --> H[İşlenen kareyi çıktı videosuna kaydetme]
    H --> B
    C -->|Hayır| I[Videoları kapatma]
    I --> J[Performans analizi ve FPS grafikleri]
    J --> K[Çıktı videosu ve performans grafiği]
```

## 6. Projenin Çalıştırılması

`input.mp4` dosyasını proje klasörüne ekledikten sonra aşağıdaki komutu çalıştırın:

```bash
python rt_detr.py
```

Program her kare için nesne sayısını, model inference süresini ve Detection FPS değerini terminalde gösterir.

Örnek terminal çıktısı (temsili değerler):

```text
========== MODEL ==========
Model: PekingU/rtdetr_r18vd
Device: CPU
Object Queries: 300
Image Size: 640
Confidence Threshold: 0.5

========== VIDEO ==========
Video: input.mp4
Resolution: 1280 x 720
Video FPS: 30.0
Total Frames: 750

========== VIDEO PROCESSING ==========
Frame: 1/750 | Objects: 12 | Inference: 350.00 ms | Detection FPS: 2.65
Frame: 2/750 | Objects: 14 | Inference: 310.00 ms | Detection FPS: 3.01
...

========== PERFORMANCE ==========
Total Processed Frames: 750
Total Processing Time: 255.00 sec
Average Inference Time: 300.00 ms
Average Detection Time: 325.00 ms
Input Video FPS: 30.00
Inference FPS: 3.33
Detection FPS: 3.08
End-to-End FPS: 2.94
Real-Time Processing: NO

========== PROJECT COMPLETED ==========
Detection Video: outputs/rt_detr_detection.mp4
Performance Plot: outputs/rt_detr_performance.png
```

## 7. Performans Metrikleri

| Metrik | Açıklama |
|---|---|
| Inference Time | Yalnızca modelin bir kareyi işlemesi için geçen süre. |
| Detection Time | Preprocessing, inference ve post-processing toplam süresi. |
| Input Video FPS | Kaynak videonun saniyedeki kare sayısı. |
| Inference FPS | İşlenen kare sayısının toplam model inference süresine oranı. |
| Detection FPS | İşlenen kare sayısının toplam detection süresine oranı. |
| End-to-End FPS | İşlenen kare sayısının video okuma, detection, çizim ve kayıt dahil toplam işlem süresine oranı. |
| Real-Time Processing | Ölçülen ortalama End-to-End FPS değerinin kaynak video FPS değerine yetişip yetişmediğini gösterir. |

Kare bazında FPS hesabı:

```text
Detection FPS = 1 / Detection Time (saniye)
```

Genel sistem performansı:

```text
End-to-End FPS = Toplam İşlenen Kare / Toplam İşleme Süresi (saniye)
```

End-to-End FPS değerinin kaynak video FPS değerine eşit veya daha yüksek olması, ortalama işleme hızının kaynak videoya yetiştiğini gösterir; tek başına her karenin gerçek zamanlı gecikme sınırına uyduğunu garanti etmez.

## 8. Proje Çıktıları

### `outputs/rt_detr_detection.mp4`

Her kare üzerinde aşağıdaki bilgiler yer alır:

- Bounding box
- Sınıf adı ve confidence score
- Detection FPS
- Inference süresi (ms)
- Tespit edilen nesne sayısı

Çıktı videosu kaynak videonun çözünürlüğü ve FPS değeriyle kaydedilir. İşleme gerçek zamandan yavaş olsa bile çıktı videosu normal hızında oynatılır. OpenCV ile oluşturulan çıktı videosu ses içermez.

### `outputs/rt_detr_performance.png`

İki performans grafiği içerir:

- **RT-DETR Inference Time:** Kare bazlı inference süreleri ve ortalama inference süresi.
- **RT-DETR Detection FPS:** Kare bazlı Detection FPS değerleri, genel Detection FPS ve kaynak video FPS referansı.

## 9. Notlar

CPU performansı donanıma, kütüphane sürümlerine ve giriş görüntüsü boyutuna bağlıdır. Gerçek zamanlı çalışma garanti edilmez. İlk kareye ait başlangıç gecikmesi ölçümlere dahildir; terminalde gösterilen örnek değerler gerçek bir benchmark sonucu değildir. Proje kodu gerçek girdi videosu üzerinde burada çalıştırılarak doğrulanmamıştır.
