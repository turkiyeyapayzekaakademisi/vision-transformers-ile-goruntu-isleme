# Grounding DINO ile İnteraktif Open-Vocabulary Detection

Bu projede pretrained Grounding DINO modeli kullanılarak `input.png` görüntüsü üzerinde terminalden girilen doğal dil ifadeleri ile nesne tespiti gerçekleştirilir.

Model ve görüntü program başlangıcında yalnızca bir kez yüklenir. Kullanıcı, programı yeniden başlatmadan farklı nesneleri arayabilir. Her arama sonucunda bounding box, metinsel etiket ve eşleşme skoru elde edilir; sonuçlar ayrı görseller olarak kaydedilir.

Tüm işlemler **CPU** üzerinde gerçekleştirilir. Model eğitimi veya fine-tuning yapılmaz.

## Eğitim ve Uygulama Aşamaları

| Aşama | Yapılacak İşlemler |
|---|---|
| Pretrained Grounding DINO Modelinin Hazırlanması | Pretrained Grounding DINO Tiny modeli ve processor yüklenerek inference için hazırlanacaktır. |
| Görüntü ve Kullanıcı Prompt'unun Hazırlanması | `input.png` yüklenecek ve terminal üzerinden İngilizce arama ifadeleri alınacaktır. |
| Grounding DINO ile İnteraktif Prompt Tabanlı Nesne Tespiti | Görüntü ve metin tensor formatına dönüştürülerek her kullanıcı sorgusu için inference gerçekleştirilecektir. |
| Detection Sonuçlarının İşlenmesi ve Bounding Box Koordinatlarının Elde Edilmesi | Ham model çıktıları eşik değerlerine göre filtrelenecek; skorlar, metinsel etiketler ve piksel koordinatları elde edilecektir. |
| Detection Sonuçlarının Görselleştirilmesi ve Kaydedilmesi | Her arama sonucunda bounding box, etiket ve skor görüntü üzerine çizilecek ve PNG dosyası olarak kaydedilecektir. |
| Farklı Prompt'lar ile Open-Vocabulary Detection Testleri | Standart nesneler, renk ve görünüm özellikleri, doğal dil betimlemeleri, COCO dışındaki nesneler ve negatif örnekler ile sistem test edilecektir. |

## Proje Akışı

```mermaid
flowchart TD
    A[Pretrained Grounding DINO ve Processor] --> C[Model ve görüntü hazır]
    B[input.png] --> C
    C --> D[Terminalden arama ifadesi al]
    D --> E{Prompt exit mi?}
    E -->|Evet| Z[Programı sonlandır]
    E -->|Hayır| F{Prompt boş mu?}
    F -->|Evet| D
    F -->|Hayır| G[Image and Text Preprocessing]
    G --> H[Grounding DINO Inference]
    H --> I[Post-processing ve Threshold]
    I --> J[Bounding Box, Text Label ve Score]
    J --> K[Sonuçları terminalde göster]
    K --> L[Görselleştir ve PNG olarak kaydet]
    L --> D
```

## Proje Dosya Yapısı

```text
grounding-dino-project/
├── input.png
├── requirements.txt
├── config.py
├── grounding_dino.py
└── outputs/
    ├── 001_dog.png
    ├── 002_black_dog.png
    ├── 003_red_car.png
    ├── 004_traffic_cone_trash_bin.png
    └── 005_elephant.png
```

| Dosya / Klasör | Görevi |
|---|---|
| `input.png` | Nesne tespiti yapılacak girdi görüntüsü. |
| `requirements.txt` | Proje için gerekli Python kütüphaneleri. |
| `config.py` | Model, görüntü, threshold ve çıktı ayarları. |
| `grounding_dino.py` | İnteraktif arama, inference, post-processing ve görselleştirme işlemleri. |
| `outputs/` | Arama sonuçlarının kaydedildiği, otomatik oluşturulan klasör. |

## Sanal Ortam ve Kütüphane Kurulumu

Proje klasörüne girin:

```bash
cd grounding-dino-project
```

Sanal ortam oluşturun:

```bash
python -m venv venv
```

Windows CMD üzerinde aktifleştirin:

```bat
venv\Scripts\activate
```

Windows PowerShell kullanıyorsanız:

```powershell
.\venv\Scripts\Activate.ps1
```

Pip'i güncelleyin:

```bash
python -m pip install --upgrade pip
```

### requirements.txt

```txt
# Grounding DINO modelini çalıştırmak ve tensor işlemleri için kullanılır.
torch

# Görüntü dönüşümleri ve vision model bağımlılıkları için kullanılır.
torchvision

# Pretrained Grounding DINO modelini ve processor'ı yüklemek için kullanılır.
transformers>=5.0.0,<6.0.0

# Görüntü dosyalarını okumak ve RGB formatına dönüştürmek için kullanılır.
Pillow

# Bounding box çizmek ve detection sonuçlarını görselleştirmek için kullanılır.
matplotlib
```

Kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

## Kullanılan Model

```text
Model       : IDEA-Research/grounding-dino-tiny
Device      : CPU
Task        : Open-Vocabulary Object Detection
Training    : Yok
Fine-Tuning : Yok
```

Model ve processor Hugging Face Transformers üzerinden yüklenir. İlk çalıştırmada pretrained model dosyalarının indirilmesi için internet bağlantısı gerekir.

## Girdi Görüntüsü

Hazırlanan görüntüyü proje klasöründe `input.png` adıyla bulundurun. Test görüntüsünde otomobiller, köpekler, bisiklet, yayalar, bank, trafik konisi ve çöp kutusu gibi farklı nesneler yer almaktadır.

Tüm aramalar aynı görüntü üzerinde gerçekleştirilir.

## Proje Parametreleri

`config.py` dosyasında aşağıdaki ayarlar bulunur:

```python
# Pretrained Grounding DINO modelinin adıdır.
MODEL_NAME = "IDEA-Research/grounding-dino-tiny"

# Nesne tespiti yapılacak görüntünün dosya yoludur.
INPUT_IMAGE = "input.png"

# Nesne tahminlerinin kabul edilmesi için gereken minimum skordur.
BOX_THRESHOLD = 0.30

# Nesne ile metin token'larının eşleşmesi için kullanılan eşik değeridir.
TEXT_THRESHOLD = 0.25

# Detection sonuçlarının kaydedileceği klasördür.
OUTPUT_DIR = "outputs"

# Detection sonucunun grafik penceresinde gösterilmesini sağlar.
SHOW_IMAGE = True
```

| Parametre | Açıklama |
|---|---|
| `MODEL_NAME` | Pretrained modelin Hugging Face üzerindeki adıdır. |
| `INPUT_IMAGE` | Girdi görüntüsünün dosya yoludur. |
| `BOX_THRESHOLD` | Nesne tahminlerinin filtrelenmesinde kullanılan skor eşiğidir. |
| `TEXT_THRESHOLD` | Tahminle ilişkilendirilecek metin token'larının eşleşme eşiğidir. |
| `OUTPUT_DIR` | Çıktı görsellerinin kaydedileceği klasördür. |
| `SHOW_IMAGE` | `True` ise sonuç grafik penceresinde gösterilir; `False` ise yalnızca kaydedilir. |

Prompt'lar `config.py` içerisinde sabit olarak tanımlanmaz. Kullanıcı arama ifadelerini çalışma sırasında terminalden girer.

## Projenin Çalıştırılması

Proje klasöründe aşağıdaki komutu çalıştırın:

```bash
python grounding_dino.py
```

Model yüklendikten sonra terminalde arama ifadesi girin:

```text
Aramak istediğiniz nesne: black dog
```

- Arama ifadelerini İngilizce girin.
- Birden fazla nesneyi aynı anda aramak için ifadeleri nokta ile ayırın: `car. dog. bicycle.`
- Program, prompt'un sonunda nokta yoksa otomatik olarak ekler.
- Boş girdiler atlanır.
- `SHOW_IMAGE = True` ise yeni arama yapmak için açılan grafik penceresini kapatın.
- Programı sonlandırmak için `exit` yazın.

## Model Girdileri ve Detection Çıktıları

Processor, görüntüyü ve prompt'u birlikte işler:

| Model Girdisi | Açıklama |
|---|---|
| `pixel_values` | Modelin işleyeceği görüntü tensor'udur. |
| `input_ids` | Metinsel prompt'un token ID'leridir. |

Inference sonrasında modelin `logits` ve `pred_boxes` çıktıları elde edilir. `post_process_grounded_object_detection()` fonksiyonu ile bu çıktılar işlenir.

| Detection Çıktısı | Açıklama |
|---|---|
| `scores` | Nesne tahminlerinin eşleşme skorlarıdır. |
| `text_labels` | Prompt içerisindeki eşleşen token'lardan oluşturulan metinsel etiketlerdir. |
| `boxes` | Orijinal görüntü boyutuna dönüştürülmüş `[x_min, y_min, x_max, y_max]` koordinatlarıdır. |

## Test Metinleri

Aşağıdaki ifadeler terminalde doğrudan kullanılabilir. Her testin amacı, modelin farklı bir kullanım biçimini gözlemlemektir.

### Standard Object Detection

| Test Metni | Aranan Nesne |
|---|---|
| `car` | Otomobiller |
| `person` | İnsanlar |
| `dog` | Köpekler |
| `bicycle` | Bisikletler |
| `bench` | Banklar |
| `backpack` | Sırt çantaları |

### Attribute-Based Detection

| Test Metni | Aranan Nesne |
|---|---|
| `red car` | Kırmızı otomobil |
| `white car` | Beyaz otomobil |
| `black dog` | Siyah köpek |
| `golden retriever` | Golden Retriever cinsi köpek |
| `orange traffic cone` | Turuncu trafik konisi |
| `wooden bench` | Ahşap bank |
| `red awning` | Kırmızı tente |

### Referring Expression Detection

| Test Metni | Aranan Nesne |
|---|---|
| `person wearing a hat` | Şapka takan kişi |
| `person with a backpack` | Sırt çantalı kişi |
| `dog sitting on the sidewalk` | Kaldırımda oturan köpek |
| `dog lying on the ground` | Yerde yatan köpek |
| `dog next to a bench` | Bankın yanındaki köpek |
| `person holding a coffee cup` | Elinde kahve bardağı bulunan kişi |

### Open-Vocabulary Detection

COCO'nun standart 80 nesne kategorisi dışında kalan nesneler, ek model eğitimi yapılmadan aranır.

| Test Metni | Aranan Nesne |
|---|---|
| `traffic cone` | Trafik konisi |
| `trash bin` | Çöp kutusu |
| `awning` | Tente |
| `paving stone` | Kaldırım taşı |
| `storefront` | Mağaza cephesi |
| `cafe sign` | Kafe tabelası |

### Multiple Object Detection

Aynı aramada birden fazla nesne ifadesi kullanılabilir. Aşağıdaki satırların her biri ayrı bir arama örneğidir:

```text
car. person. dog. bicycle.
red car. white car.
black dog. golden retriever.
person wearing a hat. person with a backpack.
traffic cone. trash bin. wooden bench.
red car. black dog. traffic cone. person wearing a hat.
```

### Negative Detection Test

Görüntüde bulunmayan nesneler aranarak yanlış pozitif tahminler incelenir:

```text
airplane
elephant
helicopter
refrigerator
```

İdeal olarak bu sorgularda hiçbir tahmin eşik değerini geçmemelidir. Ancak model yanlış pozitif sonuçlar üretebilir.

### Önerilen Test Sıralaması

| Test | Prompt | Amaç |
|---|---|---|
| Standard Detection | `dog` | Tüm köpekleri aramak. |
| Attribute-Based Detection | `black dog` | Siyah köpeği ayırt etmeyi denemek. |
| Fine-Grained Detection | `golden retriever` | Belirli bir köpek cinsini aramak. |
| Referring Expression Detection | `dog lying on the ground` | Nesneyi doğal dil ile betimlemek. |
| Open-Vocabulary Detection | `traffic cone` | COCO dışındaki bir nesneyi aramak. |
| Multiple Object Detection | `traffic cone. trash bin. red car.` | Birden fazla nesneyi birlikte aramak. |
| Negative Detection Test | `elephant` | Görüntüde bulunmayan bir nesneyi aramak. |

## Örnek Terminal Çıktısı

Aşağıdaki değerler temsilidir; gerçek inference sonuçları değildir.

```text
========== MODEL ==========
Model: IDEA-Research/grounding-dino-tiny
Device: CPU
Box Threshold: 0.3
Text Threshold: 0.25

========== IMAGE ==========
Image: input.png

========== GROUNDING DINO SEARCH ==========
Aramak istediğiniz nesneyi İngilizce olarak yazın.
Birden fazla nesneyi nokta ile ayırabilirsiniz.
Programdan çıkmak için 'exit' yazın.

Aramak istediğiniz nesne: dog

========== DETECTIONS ==========
Detection Count: 2
1. dog | Score: 0.8921 | Box: [...]
2. dog | Score: 0.8652 | Box: [...]
Saved: outputs/001_dog.png

Aramak istediğiniz nesne: black dog

========== DETECTIONS ==========
Detection Count: 1
1. black dog | Score: 0.8724 | Box: [...]
Saved: outputs/002_black_dog.png

Aramak istediğiniz nesne: elephant

========== DETECTIONS ==========
Detection Count: 0
Eşik değerini geçen nesne bulunamadı.
Saved: outputs/003_elephant.png

Aramak istediğiniz nesne: exit
Program sonlandırıldı.
```

Program ayrıca her aramada `MODEL INPUT` ve `RAW MODEL OUTPUT` başlıkları altında girdi ve çıktı tensor boyutlarını gösterir. Örnekte okunabilirlik için bu satırlar kısaltılmıştır.

## Proje Çıktıları

Her arama sonucu `outputs/` klasörüne ayrı bir PNG dosyası olarak kaydedilir. Dosya adı arama numarası ve prompt'tan oluşturulur. Aynı isimli bir dosya mevcutsa üzerine yazılmaz.

Örnek:

```text
outputs/
├── 001_dog.png
├── 002_black_dog.png
└── 003_elephant.png
```

Çıktı görsellerinde kullanıcı prompt'u, toplam detection sayısı, bounding box, metinsel etiket ve eşleşme skoru bulunur. Hiçbir tahmin eşik değerini geçmese bile sonuç görseli kaydedilir.

## Sonuçların Değerlendirilmesi

- Standart nesne sorguları ile renk veya betimleme içeren sorguların sonuçlarını karşılaştırın.
- COCO dışındaki nesnelerin ek eğitim yapılmadan tespit edilip edilemediğini inceleyin.
- Birden fazla nesne içeren prompt'larda doğru ve hatalı eşleşmeleri gözlemleyin.
- Negatif testlerde yanlış pozitif tahminleri kontrol edin.

Başlangıç eşik değerleri `BOX_THRESHOLD = 0.30` ve `TEXT_THRESHOLD = 0.25` olarak belirlenmiştir. Gerektiğinde `config.py` üzerinden değiştirilebilir. Düşük eşik değerleri daha fazla tahmin veya metin eşleşmesi üretebilir, ancak hatalı sonuçları da artırabilir.

Modelin tüm renkleri, nesne özelliklerini ve karmaşık betimlemeleri doğru yorumlaması garanti değildir. Eşleşme skorları kalibre edilmiş doğruluk olasılıkları olarak yorumlanmamalıdır. Kod gerçek `input.png` üzerinde çalıştırılarak doğrulanmamıştır; test metinleri ve örnek skorlar uygulama sırasında değerlendirilmelidir.

## Kaynaklar

- [Grounding DINO Tiny — Hugging Face](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- [Grounding DINO — Transformers Dokümantasyonu](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
