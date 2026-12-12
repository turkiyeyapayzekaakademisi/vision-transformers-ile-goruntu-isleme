# Video Transformer — TimeSformer ile Action Recognition

Bu projede `input.mp4` videosundan eşit aralıklı 8 kare seçilir ve Kinetics-400 üzerinde fine-tune edilmiş TimeSformer modeliyle video genelindeki aktivite tahmin edilir. Eğitim veya fine-tuning yapılmaz; bütün model işlemleri CPU üzerinde gerçekleşir.

| Aşama | Yapılacak İşlemler |
|---|---|
| Proje Altyapısı ve Pretrained TimeSformer Modelinin Hazırlanması | Sanal ortam, bağımlılıklar, model ve image processor hazırlanır. |
| OpenCV ile Video Okuma ve Frame Sampling | Video okunur ve eşit aralıklı 8 RGB kare seçilir. |
| Video Karelerinin Model İçin Hazırlanması | Resize, center crop, rescale, normalization ve tensor dönüşümü yapılır. |
| TimeSformer ile Action Recognition | Encoder ve classification head çıktıları elde edilir. |
| Classification Sonuçlarının İşlenmesi ve Görselleştirilmesi | Softmax ve Top-5 tahminleri hesaplanır; kareler ve tahmin grafiği kaydedilir. |

## Proje klasör yapısı

```text
video-transformer/
├── input.mp4           # Kendi video dosyanızı ekleyin.
├── config.py
├── requirements.txt
├── timesformer.py
├── README.md
└── outputs/
    ├── sampled_frames.png  # Çalıştırınca oluşur.
    └── predictions.png    # Çalıştırınca oluşur.
```

## Kurulum

Windows üzerinde Python 3.11 veya 3.12 önerilir. Terminali `video-transformer` klasöründe açın.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

CMD kullanıyorsanız `venv\Scripts\activate.bat` ile etkinleştirin.

CPU için PyTorch ve torchvision paketlerini önce resmi CPU deposundan yükleyin:

```powershell
python -m pip install "torch>=2.6,<3" torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

`requirements.txt` içerisinde her kütüphanenin görevi yorum satırlarıyla açıklanmıştır. Transformers 4.57 serisi (5 öncesi API) seçilmiştir. Checkpoint `.bin` formatında olduğundan PyTorch 2.6 ve üstü kullanılır.

## Model

| Özellik | Değer |
|---|---|
| Checkpoint | `facebook/timesformer-base-finetuned-k400` |
| Veri seti | Kinetics-400 |
| Aktivite sınıfı | 400 |
| Kare sayısı | 8 |
| Model giriş boyutu | 224 × 224 |
| Patch size | 16 × 16 |
| Hidden size | 768 |
| Encoder katmanı | 12 |
| Attention tipi | Divided Space-Time Attention |
| Device | CPU |

Model ağırlıkları ilk çalıştırmada Hugging Face üzerinden indirilir (yaklaşık 486 MB). Sonraki çalıştırmalarda önbellek kullanılır. Model lisansı CC BY-NC 4.0'dır; ticari eğitim veya ürün kullanımından önce lisans uygunluğunu kontrol edin.

## Konfigürasyon

| Parametre | Açıklama |
|---|---|
| `MODEL_NAME` | Pretrained modelin Hugging Face adresi. |
| `INPUT_VIDEO` | Girdi dosyası, varsayılan `input.mp4`. |
| `NUM_FRAMES` | Modelin beklediği 8 kare; değiştirilmemelidir. |
| `TOP_K` | En yüksek skorlu 5 sınıf. |
| `OUTPUT_DIR` | Çıktı klasörü. |

## Proje akış diyagramı

```mermaid
flowchart TD
    A[input.mp4] --> B[OpenCV ile Video Okuma]
    B --> C[Uniform Frame Sampling - 8 Kare]
    C --> D[Image Processor]
    D --> E[Patch ve Position Embeddings]
    E --> F[TimeSformer Encoder]
    F --> G[CLS Token ve Classification Head]
    G --> H[400 Logits]
    H --> I[Softmax ve Top-K]
    I --> J[predictions.png]
    C --> K[sampled_frames.png]
```

Frame sampling, ilk ve son kare dahil olmak üzere okunabilir kareler üzerinden eşit aralıklı indeksler seçer. Video sekiz kareden kısa ise bazı indeksler tekrarlanır. İki geçişli okuma yalnızca seçilmiş kareleri bellekte tutar. Grafik orijinal RGB kareleri gösterir; model ise processor tarafından merkezden kırpılmış kareleri kullanır.

## Model girdi ve çıktıları

| Tensor | Beklenen shape | Açıklama |
|---|---|---|
| Pixel Values | `(1, 8, 3, 224, 224)` | Batch, kare, RGB kanal, yükseklik, genişlik. |
| Embedding Output | `(1, 1569, 768)` | 8 × 196 patch token + 1 CLS token. |
| Last Hidden State | `(1, 1569, 768)` | Son encoder katmanının token temsilleri. |
| Logits | `(1, 400)` | 400 aktivite sınıfına ait ham skorlar. |
| Probabilities | `(1, 400)` | Softmax sonrası sınıf olasılıkları. |

## Çalıştırma

Kendi `input.mp4` dosyanızı proje ana klasörüne kopyalayın. Ardından:

```powershell
python timesformer.py
```

CPU üzerinde inference birkaç saniyeden daha uzun sürebilir; donanıma göre değişir. Program terminalde inference başlangıcını ve tamamlanma durumunu bildirir. Grafikler otomatik kaydedilir; açık pencere veya kullanıcı girdisi beklenmez.

## Örnek terminal çıktısı

Aşağıdaki sınıf ve skorlar temsilidir; gerçek sonuç video içeriğine bağlıdır.

```text
========== FRAME SAMPLING ==========
Video: input.mp4
FPS: 30.0
Total Frames: 150
Sampled Frame Indices: [0, 21, 43, 64, 85, 106, 128, 149]
Sampled Frames: 8

========== MODEL INPUT ==========
Pixel Values Shape: (1, 8, 3, 224, 224)

========== RAW MODEL OUTPUT ==========
Embedding Output Shape: (1, 1569, 768)
Last Hidden State Shape: (1, 1569, 768)
Logits Shape: (1, 400)

========== TOP-5 PREDICTIONS ==========
1. dribbling basketball | 88.00%
2. shooting basketball | 6.00%
3. dunking basketball | 2.00%
4. playing volleyball | 1.00%
5. juggling balls | 0.50%
Predicted Action: dribbling basketball
```

## Proje çıktıları

| Dosya | Açıklama |
|---|---|
| `outputs/sampled_frames.png` | Sekiz örneklenen karenin indeksleri ve FPS geçerliyse yaklaşık zamanlarıyla gösterimi. |
| `outputs/predictions.png` | En yüksek skorlu aktivite ve Top-5 sınıf olasılık grafiği. |

Yeni bir video denemek için `input.mp4` dosyasını değiştirip tekrar çalıştırın. Çıktılar aynı adlarla yeniden yazılır. Model tek bir video klibini sınıflandırır; hareketin başlangıç ve bitiş zamanlarını veya nesne konumlarını tahmin etmez. Uzun videolarda eşit aralıklı örnekleme kısa aktiviteleri kaçırabilir. Softmax skorları gerçek doğruluk ölçümü değildir ve model 400 sınıftan birini seçmeye çalışır; bilinmeyen aktiviteyi güvenilir biçimde reddetmez.

## Kaynaklar

- [Model ve lisans](https://huggingface.co/facebook/timesformer-base-finetuned-k400)
- [Checkpoint konfigürasyonu](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/main/config.json)
- [Processor konfigürasyonu](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/main/preprocessor_config.json)
- [TimeSformer dokümantasyonu](https://huggingface.co/docs/transformers/v4.47.1/model_doc/timesformer)
- [TimeSformer makalesi](https://arxiv.org/abs/2102.05095)

## Test durumu

Python sözdizimi, kısa sentetik MP4 ile kare örnekleme ve grafik kaydetme fonksiyonları kontrol edilmiştir. Gerçek pretrained model ağırlıklarıyla inference ve Windows ortamında uçtan uca çalışma bu ortamda test edilmemiştir. Girdi video dosyası ZIP'e dahil değildir.
