# Dosya ve klasör yollarını yönetmek için kullanıyoruz.
from pathlib import Path
# MP4 dosyasını okumak ve renk kanallarını dönüştürmek için kullanıyoruz.
import cv2
# Eşit aralıklı kare indekslerini hesaplamak için kullanıyoruz.
import numpy as np
# Tensor işlemleri ve model inference için kullanıyoruz.
import torch
# Sonuçları grafik olarak kaydetmek için kullanıyoruz.
import matplotlib.pyplot as plt
# Proje ayarlarını ayrı konfigürasyon dosyasından alıyoruz.
from config import MODEL_NAME, INPUT_VIDEO, NUM_FRAMES, TOP_K, OUTPUT_DIR


# ============================================================
# OPENCV İLE VIDEO OKUMA VE FRAME SAMPLING
# ============================================================

# Videodan eşit aralıklarla istenen sayıda RGB kare seçen fonksiyondur.
def sample_frames(video_path, num_frames):
    # Video dosyasını OpenCV ile açıyoruz.
    capture = cv2.VideoCapture(str(video_path))
    # Dosyanın açılıp açılmadığını kontrol ediyoruz.
    if not capture.isOpened():
        # Kaynak kullanımı sona erdiği için video nesnesini serbest bırakıyoruz.
        capture.release()
        # Video okunamıyorsa açıklayıcı bir hata veriyoruz.
        raise RuntimeError(f"Video açılamadı: {video_path}")
    # Videonun saniyedeki kare sayısını alıyoruz.
    fps = capture.get(cv2.CAP_PROP_FPS)
    # Gerçek okunabilir kare sayısını hesaplamak için sayacı başlatıyoruz.
    total_frames = 0
    # Video kaynağını hata oluşsa bile kapatmak için try kullanıyoruz.
    try:
        # Videonun sonuna kadar ilerleyerek kareleri sayıyoruz.
        while capture.grab():
            # Başarıyla alınan her kare için sayacı artırıyoruz.
            total_frames += 1
    # Video kaynağını her durumda kapatıyoruz.
    finally:
        # Birinci okuma işlemini bitiriyoruz.
        capture.release()
    # Boş veya bozuk videonun işlenmesini engelliyoruz.
    if total_frames == 0:
        # Okunabilir kare yoksa hata veriyoruz.
        raise RuntimeError("Videoda okunabilir kare bulunamadı.")
    # İlk ve son kare dahil olacak şekilde eşit aralıklı indeksler üretiyoruz.
    indices = np.rint(np.linspace(0, total_frames - 1, num_frames)).astype(int)
    # Kısa videolarda tekrarlanan indeksleri yalnızca bir kez okumak için küme oluşturuyoruz.
    wanted = set(indices.tolist())
    # Seçilen kareleri indeksleriyle saklamak için sözlük oluşturuyoruz.
    selected = {}
    # İkinci okumada yalnızca seçilen kareleri belleğe alıyoruz.
    capture = cv2.VideoCapture(str(video_path))
    # İkinci açma işleminin başarılı olduğunu doğruluyoruz.
    if not capture.isOpened():
        # Video kaynağını serbest bırakıyoruz.
        capture.release()
        # Video yeniden açılamazsa hata veriyoruz.
        raise RuntimeError("Video ikinci okumada açılamadı.")
    # Kaynağın güvenli biçimde kapatılması için try kullanıyoruz.
    try:
        # Son seçilen kareye kadar videoyu sıralı olarak okuyoruz.
        for index in range(int(indices[-1]) + 1):
            # Bir sonraki kareyi BGR formatında alıyoruz.
            success, frame = capture.read()
            # Okuma başarısız olursa döngüyü durduruyoruz.
            if not success:
                # Eksik kare kontrolünü döngü sonrasında yapacağız.
                break
            # Sadece örnekleme listesinde bulunan kareleri saklıyoruz.
            if index in wanted:
                # OpenCV'nin BGR formatını modelin beklediği RGB formatına dönüştürüyoruz.
                selected[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Okuma başarılı olsa da olmasa da kaynağı kapatıyoruz.
    finally:
        # İkinci video okumasını bitiriyoruz.
        capture.release()
    # Tüm gerekli karelerin okunduğunu kontrol ediyoruz.
    if not wanted.issubset(selected):
        # Eksik karelerle sessizce tahmin yapmak yerine hata veriyoruz.
        raise RuntimeError("Bazı örneklenen kareler okunamadı; videoyu kontrol edin.")
    # Kareleri zaman sırasına diziyoruz; çok kısa videolarda indeks tekrarı korunur.
    frames = [selected[int(index)] for index in indices]
    # Kareleri, indeksleri ve video bilgilerini ana programa döndürüyoruz.
    return frames, indices, fps, total_frames


# ============================================================
# CLASSIFICATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ
# ============================================================

# Seçilen sekiz kareyi ve Top-K tahminlerini iki PNG dosyasına kaydediyoruz.
def save_visualizations(frames, indices, fps, labels, scores, output_dir):
    # Sekiz kareyi 2 satır ve 4 sütun şeklinde yerleştiriyoruz.
    figure, axes = plt.subplots(2, 4, figsize=(14, 7))
    # Her kareyi ilgili grafik eksenine çiziyoruz.
    for axis, frame, index in zip(axes.flat, frames, indices):
        # Orijinal RGB kareyi gösteriyoruz (modelin merkez kırpması uygulanmamıştır).
        axis.imshow(frame)
        # FPS geçerliyse karenin yaklaşık zamanını hesaplıyoruz.
        timestamp = f" | {index / fps:.2f}s" if np.isfinite(fps) and fps > 0 else ""
        # Kare indeksini ve yaklaşık zamanı başlıkta gösteriyoruz.
        axis.set_title(f"Frame {index}{timestamp}")
        # Piksel koordinat eksenlerini gizliyoruz.
        axis.axis("off")
    # Görselin genel başlığını belirliyoruz.
    figure.suptitle("TimeSformer - Uniform Frame Sampling")
    # Grafiklerin çakışmasını engelliyoruz.
    figure.tight_layout()
    # Seçilen kareleri PNG olarak kaydediyoruz.
    figure.savefig(output_dir / "sampled_frames.png", dpi=160, bbox_inches="tight")
    # Grafik belleğini serbest bırakıyoruz.
    plt.close(figure)
    # Aktivite tahminleri için yeni bir grafik oluşturuyoruz.
    figure, axis = plt.subplots(figsize=(10, 5))
    # Softmax skorlarını yüzde cinsine dönüştürüyoruz.
    percentages = np.asarray(scores) * 100
    # En yüksek tahmini mavi, diğer tahminleri gri renkle gösteriyoruz.
    colors = ["#527d9f"] + ["#a8b2bc"] * (len(labels) - 1)
    # Sınıf olasılıklarını yatay çubuk grafik olarak çiziyoruz.
    bars = axis.barh(labels, percentages, color=colors)
    # En yüksek skorlu tahminin üstte görünmesini sağlıyoruz.
    axis.invert_yaxis()
    # Her çubuğun sonuna yüzde değerini yazıyoruz.
    axis.bar_label(bars, fmt="%.2f%%", padding=4)
    # Olasılık ölçeğini 0-100 olarak belirliyoruz; metin için ek boşluk bırakıyoruz.
    axis.set_xlim(0, 110)
    # Yatay eksende 100'e kadar düzenli aralıklar gösteriyoruz.
    axis.set_xticks(np.arange(0, 101, 20))
    # Grafiğin başlığında modelin en yüksek skorlu tahminini gösteriyoruz.
    axis.set_title(f"Predicted action: {labels[0]}")
    # Yatay eksenin anlamını belirtiyoruz.
    axis.set_xlabel("Softmax probability (%)")
    # Grafik yerleşimini düzenliyoruz.
    figure.tight_layout()
    # Top-K tahmin grafiğini kaydediyoruz.
    figure.savefig(output_dir / "predictions.png", dpi=160, bbox_inches="tight")
    # Grafik belleğini serbest bırakıyoruz.
    plt.close(figure)


# Ana uygulama akışını başlatan fonksiyondur.
def main():
    # ============================================================
    # PROJE ALTYAPISI VE PRETRAINED TIMESFORMER MODELİNİN HAZIRLANMASI
    # ============================================================
    # Dosya yollarını Python dosyasının konumuna göre belirliyoruz.
    base_dir = Path(__file__).resolve().parent
    # Girdi videosunun tam yolunu oluşturuyoruz.
    video_path = base_dir / INPUT_VIDEO
    # Çıktı klasörünün tam yolunu oluşturuyoruz.
    output_dir = base_dir / OUTPUT_DIR
    # Modeli indirmeden önce girdi dosyasının varlığını kontrol ediyoruz.
    if not video_path.is_file():
        # Kullanıcıya videoyu nereye koyması gerektiğini bildiriyoruz.
        raise FileNotFoundError(f"Videoyu şu konuma ekleyin: {video_path}")
    # Çıktı klasörünü yoksa oluşturuyoruz.
    output_dir.mkdir(parents=True, exist_ok=True)
    # Pretrained model ve processor sınıflarını içe aktarıyoruz.
    from transformers import AutoImageProcessor, TimesformerForVideoClassification
    # İlk çalıştırmada model dosyalarının indirilebileceğini bildiriyoruz.
    print("\n========== MODEL LOADING ==========", flush=True)
    # Checkpoint'in kendi resize, crop ve normalization ayarlarını yüklüyoruz.
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    # Kinetics-400 ile eğitilmiş modeli CPU üzerine yüklüyoruz.
    model = TimesformerForVideoClassification.from_pretrained(MODEL_NAME).to("cpu")
    # Dropout gibi eğitim davranışlarını kapatıyoruz.
    model.eval()
    # Kare sayısının checkpoint konfigürasyonuna uygun olduğunu doğruluyoruz.
    if NUM_FRAMES != model.config.num_frames:
        # Yanlış kare sayısını kullanmayı engelliyoruz.
        raise ValueError(f"NUM_FRAMES değeri {model.config.num_frames} olmalıdır.")
    # Top-K değerinin modelin sınıf sayısını aşmadığını kontrol ediyoruz.
    if not 1 <= TOP_K <= model.config.num_labels:
        # Geçersiz Top-K değerini bildiriyoruz.
        raise ValueError("TOP_K geçerli bir sınıf sayısı olmalıdır.")
    # Model bilgilerini terminalde gösteriyoruz.
    print(f"Model: {MODEL_NAME} | Device: CPU")
    # Modelin parametre sayısını gösteriyoruz.
    print("Total Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    # Modelin beklediği kare sayısını gösteriyoruz.
    print("Number of Frames:", model.config.num_frames)
    # Modelin patch boyutunu gösteriyoruz.
    print("Patch Size:", model.config.patch_size)
    # Modelin embedding boyutunu gösteriyoruz.
    print("Hidden Size:", model.config.hidden_size)
    # Kullanılan attention tipini gösteriyoruz.
    print("Attention Type:", model.config.attention_type)
    # Encoder katman sayısını gösteriyoruz.
    print("Transformer Layers:", model.config.num_hidden_layers)
    # Aktivite sınıfı sayısını gösteriyoruz.
    print("Number of Classes:", model.config.num_labels)

    # ============================================================
    # OPENCV İLE VIDEO OKUMA VE FRAME SAMPLING
    # ============================================================
    # Video okuma işleminin başladığını bildiriyoruz.
    print("\n========== FRAME SAMPLING ==========", flush=True)
    # Videodan zamansal olarak eşit aralıklı sekiz kare seçiyoruz.
    frames, indices, fps, total_frames = sample_frames(video_path, NUM_FRAMES)
    # Girdi dosyasının adını gösteriyoruz.
    print("Video:", video_path.name)
    # Videonun kare hızını gösteriyoruz.
    print("FPS:", fps)
    # Okunabilir toplam kare sayısını gösteriyoruz.
    print("Total Frames:", total_frames)
    # Seçilen karelerin sıfır tabanlı indekslerini gösteriyoruz.
    print("Sampled Frame Indices:", indices.tolist())
    # Seçilen karelerin sayısını gösteriyoruz.
    print("Sampled Frames:", len(frames))

    # ============================================================
    # VIDEO KARELERİNİN MODEL İÇİN HAZIRLANMASI
    # ============================================================
    # Sekiz RGB kareyi tek video olarak processor'a veriyoruz.
    inputs = processor(frames, return_tensors="pt")
    # Modelin kullanacağı video tensor'unu alıyoruz.
    pixel_values = inputs["pixel_values"]
    # Batch, time, channel, height, width boyutlarını gösteriyoruz.
    print("\n========== MODEL INPUT ==========")
    # Beklenen tensor boyutu (1, 8, 3, 224, 224) şeklindedir.
    print("Pixel Values Shape:", tuple(pixel_values.shape))

    # ============================================================
    # TIMESFORMER İLE ACTION RECOGNITION
    # ============================================================
    # CPU inference işleminin başladığını bildiriyoruz.
    print("\n========== INFERENCE START ==========", flush=True)
    # Gradient hesaplamalarını kapatarak inference bellek tüketimini azaltıyoruz.
    with torch.inference_mode():
        # Modeli çalıştırıyor ve eğitim amacıyla encoder ara çıktılarını da alıyoruz.
        outputs = model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
        # 400 aktivite sınıfına ait ham tahmin skorlarını alıyoruz.
        logits = outputs.logits
        # Ham skorları toplamı 1 olan sınıf olasılıklarına dönüştürüyoruz.
        probabilities = torch.softmax(logits, dim=-1)
        # En yüksek K adet olasılığı ve ilgili sınıf ID'lerini seçiyoruz.
        top_scores, top_ids = torch.topk(probabilities[0], k=TOP_K)
    # Modelin ham çıktı bilgilerini gösteriyoruz.
    print("\n========== RAW MODEL OUTPUT ==========")
    # Patch token'ları ve CLS token'ını içeren embedding boyutunu gösteriyoruz.
    print("Embedding Output Shape:", tuple(outputs.hidden_states[0].shape))
    # Son encoder katmanının token boyutunu gösteriyoruz.
    print("Last Hidden State Shape:", tuple(outputs.hidden_states[-1].shape))
    # Classification head tarafından üretilen ham skorların boyutunu gösteriyoruz.
    print("Logits Shape:", tuple(logits.shape))

    # ============================================================
    # CLASSIFICATION SONUÇLARININ İŞLENMESİ VE GÖRSELLEŞTİRİLMESİ
    # ============================================================
    # Tensor sınıf ID'lerini Python listesine dönüştürüyoruz.
    class_ids = top_ids.tolist()
    # Tensor olasılıklarını Python listesine dönüştürüyoruz.
    scores = top_scores.tolist()
    # Model konfigürasyonundan sınıf ID'lerine ait aktivite isimlerini alıyoruz.
    labels = [model.config.id2label[class_id] for class_id in class_ids]
    # Top-K sonuç başlığını terminalde gösteriyoruz.
    print(f"\n========== TOP-{TOP_K} PREDICTIONS ==========")
    # Her tahmini sıra numarasıyla birlikte yazdırıyoruz.
    for rank, (label, score) in enumerate(zip(labels, scores), start=1):
        # Aktivite adını ve softmax olasılığını yüzde olarak gösteriyoruz.
        print(f"{rank}. {label} | {score * 100:.2f}%")
    # En yüksek skorlu aktiviteyi özet olarak gösteriyoruz.
    print("Predicted Action:", labels[0])
    # Kare örnekleme ve tahmin grafiklerini kaydediyoruz.
    save_visualizations(frames, indices, fps, labels, scores, output_dir)
    # Projenin başarıyla tamamlandığını bildiriyoruz.
    print("\n========== PROJECT COMPLETED ==========")
    # Kare grafiğinin dosya yolunu gösteriyoruz.
    print("Sampled Frames:", output_dir / "sampled_frames.png")
    # Tahmin grafiğinin dosya yolunu gösteriyoruz.
    print("Predictions:", output_dir / "predictions.png")


# Dosya doğrudan çalıştırıldığında ana uygulamayı başlatıyoruz.
if __name__ == "__main__":
    # Model yükleme, video okuma, inference ve görselleştirme akışını çalıştırıyoruz.
    main()
