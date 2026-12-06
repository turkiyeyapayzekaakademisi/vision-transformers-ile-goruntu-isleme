# SAM 2 ile Image ve Video Segmentation

Bu projede `facebook/sam2.1-hiera-tiny` pretrained modeliyle önce görüntü üzerinde interaktif segmentation, ardından video boyunca seçilen nesnenin maskesinin takibi gerçekleştirilir. Eğitim veya fine-tuning yapılmaz; her iki uygulama CPU üzerinde çalışır.

| Aşama | Yapılacak İşlemler |
|---|---|
| Proje altyapısı ve pretrained SAM 2 | Ortam kurulumu, model ve processor yükleme. |
| Görüntü hazırlama ve image embedding | RGB görüntüyü tensor formatına çevirme, ilk tahminde embedding hesaplama ve sonraki tahminlerde tekrar kullanma. |
| İnteraktif point ve bounding box prompt | Sol/sağ tıklama ve kutu çizme ile bir hedefi seçme. |
| Prompt tabanlı image segmentation | Maske adayları ve tahmini IoU skorları, en yüksek skorlu maskeyi seçme. |
| Görüntü sonuçlarının görselleştirilmesi | Binary mask, overlay ve alternatif maske grafiği kaydetme. |
| Video object segmentation | İlk karede hedef seçimi, video inference session ve mask propagation. |
| Video sonuçlarının görselleştirilmesi | Maskeli kareleri MP4 olarak kaydetme. |

## Kurulum

Python 3.11 veya 3.12 önerilir. Proje klasöründe Windows PowerShell üzerinden:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

CMD kullanılıyorsa aktivasyon: `venv\Scripts\activate.bat`.

İlk model yüklemesinde internet bağlantısı gerekir. Model ağırlıkları Hugging Face önbelleğine indirilir. GUI için yerel masaüstü ortamı gerekir.

## Dosya yapısı

```text
sam2/
├── input.png
├── input.mp4          # Kullanıcı ekleyecek
├── requirements.txt
├── config.py
├── utils.py
├── sam2_image.py
├── sam2_video.py
├── README.md
└── outputs/
```

## Uygulama 1 — Image Segmentation

```powershell
python sam2_image.py
```

| Kontrol | İşlev |
|---|---|
| Sol tıklama | Pozitif nokta (1). |
| Sağ tıklama | Negatif nokta (0). |
| B, ardından sol tuşla sürükle | Kutu çizme modu; bırakınca nokta moduna döner. |
| Enter | Mevcut prompt ile segmentation. |
| R | Noktaları, kutuyu ve görüntülenen maskeyi temizle. Embedding korunur. |
| S | Son tahminin üç çıktı dosyasını kaydet. |
| Q veya Esc | Çıkış. |

Bütün noktalar tek nesneye ait bir prompt grubu olarak kullanılır. Farklı nesne seçmek için önce R tuşuna basılır. Modelde pozitif/negatif noktalar ve kutu birlikte kullanılabilir. İlk tahminde görüntü embedding'i hesaplanır; sonraki tahminler aynı embedding ile çalışır. Yeni noktalar eklenince önceki görüntülenen sonuç geçersiz olur; Enter ile tekrar tahmin yapın. S, önceki dosyaların üzerine yazar.

```mermaid
flowchart TD
    A[RGB Image] --> B[Image Encoder]
    B --> C[Cached Image Embeddings]
    D[Point or Box Prompt] --> E[Prompt Encoder]
    C --> F[Mask Decoder]
    E --> F
    F --> G[Mask Candidates and Predicted IoU]
    G --> H[Best Mask]
    H --> I[Overlay and Save]
```

Terminalde pixel values, embedding, mask ve IoU tensor boyutları gösterilir. IoU skoru modelin kalite tahminidir, gerçek etiketlerle ölçülmüş IoU değildir.

### Görüntü testleri

- Köpeğe pozitif nokta koyup Enter'a basın.
- Komşu arka plan bölgesine negatif nokta ekleyip yeniden tahmin alın.
- R ile temizleyin, dizüstü bilgisayarı kutu içine alın ve Enter'a basın.
- S ile sonuçları kaydedin.

## Uygulama 2 — Video Object Segmentation

Kısa bir MP4 videoyu `input.mp4` adıyla proje klasörüne yerleştirin. Hedef nesnenin ilk karede görünür olması gerekir. Örneğin yürüyen bir köpek veya hareket eden bir araç kullanılabilir. Paket içerisinde video yoktur. Örnek test videosu için model kartındaki [bedroom.mp4](https://huggingface.co/datasets/hf-internal-testing/sam2-fixtures/resolve/main/bedroom.mp4) kullanılabilir.

```powershell
python sam2_video.py
```

İlk kare açıldığında sol/sağ tıklama veya B ile kutu çizme kullanılarak tek hedef seçilir. Enter ile tracking başlatılır. R seçimleri temizler; Q veya Esc çıkış sağlar. Her kareye tekrar prompt verilmez. Modelin video inference session'ı hafızayı yönetir.

```mermaid
flowchart TD
    A[Input Video] --> B[Sample Frames]
    B --> C[First Frame Prompt]
    C --> D[Initialize SAM 2 Session]
    D --> E[Mask Propagation and Memory]
    E --> F[Overlay Frames]
    F --> G[Output MP4]
```

CPU/RAM yükünü sınırlamak için varsayılan olarak her 3. kareden biri, en fazla 24 örneklenmiş kare işlenir. Görüntü genişliği en fazla 640 pikseldir; model kendi processor çözünürlüğünü kullanır. Çıktı FPS değeri kaynak FPS / stride olarak ayarlanır. Çıktı yalnızca işlenen kesiti içerir, ses içermez. Hız ve takip kalitesi donanıma ve videoya bağlıdır.

## Ayarlar

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| MODEL_NAME | facebook/sam2.1-hiera-tiny | Model checkpoint'i |
| OVERLAY_ALPHA | 0.50 | Maske renk ağırlığı |
| DISPLAY_WIDTH | 1000 | İnteraktif pencerenin maksimum genişliği |
| VIDEO_MAX_FRAMES | 24 | Örneklenen kare üst sınırı |
| VIDEO_FRAME_STRIDE | 3 | Kare örnekleme aralığı |
| VIDEO_MAX_WIDTH | 640 | Video karelerinin maksimum genişliği |

## Proje çıktıları

| Dosya | Açıklama |
|---|---|
| outputs/segmentation_mask.png | Seçilen nesnenin siyah-beyaz maskesi. |
| outputs/segmentation_overlay.png | Orijinal görüntü üzerinde renkli maske. |
| outputs/mask_candidates.png | Maske adayları ve kalite skorlarının karşılaştırılması. |
| outputs/video_segmentation.mp4 | Seçilen nesnenin maskesinin video boyunca gösterimi. |

## Kaynaklar

- [SAM 2.1 Hiera Tiny model kartı](https://huggingface.co/facebook/sam2.1-hiera-tiny)
- [Transformers 5.8.1 SAM 2](https://huggingface.co/docs/transformers/v5.8.1/model_doc/sam2)
- [Transformers 5.8.1 SAM 2 Video](https://huggingface.co/docs/transformers/v5.8.1/model_doc/sam2_video)

## Kod açıklamaları

Dört Python dosyasındaki her işlem satırından önce Türkçe açıklama bulunur. Açıklamalar model girdilerini, tensor işlemlerini, mouse olaylarını, maske üretimini, video hafızasını ve çıktıların kaydedilmesini adım adım anlatır.

## Test durumu

Python sözdizimi kontrol edilmiştir. Gerçek pretrained inference ve yerel OpenCV GUI çalıştırılmamıştır. İlk çalıştırmada sonuçlar doğrulanmalıdır.

Bu açıklamalı sürümde Python sözdizimi ve önceki sürümle AST eşitliği doğrulanmıştır; çalışma mantığı değiştirilmemiştir.
