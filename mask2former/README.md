# Mask2Former ile Instance ve Panoptic Segmentation

Bu projede aynı trafik görüntüsü (`input.png`) üzerinde pretrained Mask2Former modelleriyle Instance Segmentation ve Panoptic Segmentation uygulanır. İki görev için ayrı Swin-Tiny checkpoint'leri kullanılır. Eğitim ve fine-tuning yapılmaz; inference CPU üzerinde gerçekleştirilir.

## Eğitim ve Uygulama Aşamaları

| Aşama | Yapılacak İşlemler |
|---|---|
| Proje Altyapısı ve Pretrained Mask2Former Modellerinin Hazırlanması | Kütüphaneler kurulur, checkpoint ve processor'lar hazırlanır. Bellek kullanımını azaltmak için modeller sırayla yüklenir. |
| Görüntünün Model İçin Hazırlanması | RGB görüntü her modelin processor'ı ile tensor formatına dönüştürülür. |
| Mask2Former ile Instance Segmentation | Her nesne örneği için bağımsız ikili maske, sınıf, segment ID ve skor alınır. |
| Mask2Former ile Panoptic Segmentation | Things ve Stuff segmentlerini içeren piksel bazlı segment ID haritası oluşturulur. |
| Segmentation Sonuçlarının Görselleştirilmesi ve Karşılaştırılması | Renkli maskeler, overlay görüntüleri ve yan yana karşılaştırma oluşturulur. |

## Proje Akışı

```mermaid
flowchart TD
    A[input.png] --> B[Image Processor]
    B --> C[Mask2Former Instance]
    C --> D[Instance Post-Processing]
    B --> E[Mask2Former Panoptic]
    E --> F[Panoptic Post-Processing]
    D --> G[Instance Mask ve Overlay]
    F --> H[Panoptic Mask ve Overlay]
    G --> I[Segmentation Comparison]
    H --> I
```

## Proje Yapısı

```text
mask2former/
├── input.png
├── requirements.txt
├── config.py
├── mask2former.py
├── README.md
└── outputs/
    ├── instance_mask.png
    ├── instance_overlay.png
    ├── panoptic_mask.png
    ├── panoptic_overlay.png
    └── segmentation_comparison.png
```

`input.png` önceki SegFormer uygulamasındaki trafik görüntüsüdür ve pakete dahildir. `outputs/` içindeki PNG dosyaları program çalıştığında oluşturulur.

## Sanal Ortam ve Kurulum

Python 3.11 veya 3.12 önerilir. ZIP dosyasını açtıktan sonra Windows terminalinde proje klasörüne girin:

```bat
cd mask2former
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

CPU sürümü PyTorch ve torchvision paketlerini birlikte yüklemek için:

```bat
python -m pip install "torch>=2.6" torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

`requirements.txt` içinde her bağımlılığın görevi yorum satırıyla belirtilmiştir. Transformers sürümü API tutarlılığı için sabitlenmiştir.

## Kullanılan Modeller

| Görev | Checkpoint |
|---|---|
| Instance Segmentation | `facebook/mask2former-swin-tiny-coco-instance` |
| Panoptic Segmentation | `facebook/mask2former-swin-tiny-coco-panoptic` |

İlk çalıştırmada model ağırlıkları Hugging Face üzerinden indirilir; internet bağlantısı ve yeterli disk alanı gerekir. Modeller sırayla yüklenir, böylece iki modelin ağırlıklarının aynı anda RAM'de tutulması gerekmez.

## Proje Parametreleri

| Parametre | Başlangıç değeri | Açıklama |
|---|---|---|
| `INSTANCE_MODEL_NAME` | `facebook/mask2former-swin-tiny-coco-instance` | Instance checkpoint'i |
| `PANOPTIC_MODEL_NAME` | `facebook/mask2former-swin-tiny-coco-panoptic` | Panoptic checkpoint'i |
| `INPUT_IMAGE` | `input.png` | Girdi görüntüsü |
| `SHORTEST_EDGE` | `640` | Model girdisinin kısa kenar hedefi |
| `LONGEST_EDGE` | `1024` | Model girdisinin uzun kenar üst sınırı |
| `SCORE_THRESHOLD` | `0.50` | Segment kabul eşiği |
| `MASK_THRESHOLD` | `0.50` | Maske eşiği |
| `OVERLAP_THRESHOLD` | `0.80` | Panoptic maske alanı eşiği |
| `OVERLAY_ALPHA` | `0.50` | Renkli maskenin overlay üzerindeki ağırlığı |
| `OUTPUT_DIR` | `outputs` | Çıktı klasörü |

CPU için giriş çözünürlüğü sınırlandırılmıştır. Küçük nesnelerin maskeleri çözünürlükten etkilenebilir. Görsel çıktıların boyutu orijinal görüntü boyutudur.

## Projenin Çalıştırılması

```bat
python mask2former.py
```

## Model Girdileri ve Çıktıları

| Tensor | Açıklama |
|---|---|
| `pixel_values` | Modelin girişine verilen normalize edilmiş görüntü tensor'u (B, 3, H, W). |
| `class_queries_logits` | Her query için sınıf skorları; son kanal no-object sınıfıdır (B, Q, C+1). |
| `masks_queries_logits` | Her query için düşük çözünürlüklü maske skorları (B, Q, Hm, Wm). |
| Instance `segmentation` | `return_binary_maps=True` ile her tespit için ayrı ikili maske (N, H, W). |
| Panoptic `segmentation` | Her pikselin segment ID'sini içeren harita (H, W). |
| `segments_info` | Segment ID, sınıf ID ve skor bilgilerini içerir. |

`B` batch boyutu, `Q` query sayısı, `C` sınıf sayısı, `N` tutulan instance sayısıdır. Ham tensor boyutları terminalde gösterilir.

## Instance Segmentation

`post_process_instance_segmentation()` ile aynı sınıfa ait otomobiller gibi ayrı nesneler için bağımsız ikili maskeler elde edilir. Maskeler çakışabilir; renkli birleşik görselde yüksek skorlu maske üstte gösterilir. Maskelenmeyen bölgeler renkli maske dosyasında siyah, overlay dosyasında orijinal halleriyle kalır.

## Panoptic Segmentation

`post_process_panoptic_segmentation()` ile Things ve Stuff kategorileri birlikte işlenir. Instance checkpoint'inin sınıf isimleri Things listesini oluşturmak için kullanılır; panoptic checkpoint'indeki diğer sınıflar Stuff olarak kabul edilir. Stuff sınıflarının ID'leri `label_ids_to_fuse` ile processor'a verilir. Her geçerli piksel tek bir segmente atanır; atanmamış pikseller de bulunabilir. Things ve Stuff bilgileri terminalde gösterilir.

## Örnek Terminal Çıktısı

```text
========== MODEL ==========
Device: CPU
Instance Classes: 80
Mask Queries: 100
Training: NO

========== INSTANCE SEGMENTATION ==========
Total Segments: ...
ID: ... | Class: car | Type: Thing | Score: ...
ID: ... | Class: car | Type: Thing | Score: ...

========== PANOPTIC SEGMENTATION ==========
Total Segments: ...
ID: ... | Class: road | Type: Stuff | Score: ...
ID: ... | Class: car  | Type: Thing | Score: ...

========== PROJECT COMPLETED ==========
...
```

Bu örnek çıktı biçimini gösterir; gerçek segmentler ve skorlar inference ile elde edilir. Stuff sınıf isimleri checkpoint'in kendi etiketlerine bağlıdır.

## Proje Çıktıları

| Dosya | Açıklama |
|---|---|
| `outputs/instance_mask.png` | Her nesne örneğini farklı renkte gösteren maske. |
| `outputs/instance_overlay.png` | Instance maskelerinin orijinal görüntü ile birleştirilmiş hali. |
| `outputs/panoptic_mask.png` | Things ve Stuff segmentlerini birlikte gösteren renkli maske. |
| `outputs/panoptic_overlay.png` | Panoptic maskenin orijinal görüntü ile birleştirilmiş hali. |
| `outputs/segmentation_comparison.png` | Orijinal görüntü ve iki overlay'in sınıf ve segment ID etiketleriyle yan yana karşılaştırılması. |

Renkler model çıktısı değil, segment ID'lerine göre üretilen görselleştirme renkleridir. Segment ID'leri iki görev arasında ortak nesne kimliği olarak kullanılamaz. Ground-truth maske bulunmadığından AP, PQ veya mIoU hesabı yapılmaz.

## Kaynaklar

- [Mask2Former Transformers API](https://huggingface.co/docs/transformers/v5.5.1/en/model_doc/mask2former)
- [Instance checkpoint](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance)
- [Panoptic checkpoint](https://huggingface.co/facebook/mask2former-swin-tiny-coco-panoptic)

## Test Durumu

Python sözdizimi ve örnek maskelerle görselleştirme fonksiyonu kontrol edilmiştir. Pretrained ağırlıklarla gerçek inference bu ortamda çalıştırılmamıştır; çıktı görselleri önceden üretilmemiştir.
