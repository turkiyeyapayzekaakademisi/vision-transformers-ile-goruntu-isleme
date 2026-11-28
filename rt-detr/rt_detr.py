# ============================================================
# KÜTÜPHANELER
# ============================================================

# Video okuma, görüntü işleme ve video kaydetme için kullanılır.
import cv2

# Model inference ve tensor işlemleri için kullanılır.
import torch

# Inference ve video işleme sürelerini ölçmek için kullanılır.
import time

# Performans grafiklerini oluşturmak için kullanılır.
import matplotlib.pyplot as plt

# Dosya ve klasör işlemleri için kullanılır.
from pathlib import Path

# Pretrained RT-DETR modelini ve image processor'ı yüklemek için kullanılır.
from transformers import AutoImageProcessor, RTDetrForObjectDetection

# Proje ayarlarını config dosyasından alıyoruz.
from config import *


def main():

    # ========================================================
    # TRAFİK VİDEOSUNU VE RT-DETR MODELİNİ HAZIRLAMA
    # ========================================================

    # Çıktı klasörünü oluşturuyoruz.
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Girdi videosunun varlığını kontrol ediyoruz.
    if not Path(INPUT_VIDEO).exists():
        raise FileNotFoundError(f"{INPUT_VIDEO} bulunamadı.")

    # Pretrained RT-DETR image processor'ını yüklüyoruz.
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    # Pretrained RT-DETR modelini CPU üzerinde yüklüyoruz.
    model = RTDetrForObjectDetection.from_pretrained(MODEL_NAME).to("cpu")

    # Modeli evaluation moduna geçiriyoruz.
    model.eval()

    # Trafik videosunu OpenCV ile açıyoruz.
    cap = cv2.VideoCapture(INPUT_VIDEO)

    # Videonun başarılı şekilde açıldığını kontrol ediyoruz.
    if not cap.isOpened():
        raise RuntimeError("Video açılamadı.")

    # Girdi videosunun FPS değerini alıyoruz.
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    # Videonun genişliğini alıyoruz.
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    # Videonun yüksekliğini alıyoruz.
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Videodaki toplam kare sayısını alıyoruz.
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Video bilgilerinin geçerli olduğunu kontrol ediyoruz.
    if not 0 < video_fps < float("inf") or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Video bilgileri okunamadı.")

    # MP4 formatı için video codec oluşturuyoruz.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # İşlenen kareleri kaydetmek için VideoWriter oluşturuyoruz.
    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        video_fps,
        (width, height),
    )

    # Çıktı videosunun oluşturulabildiğini kontrol ediyoruz.
    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError("Çıktı videosu oluşturulamadı.")

    # Bounding box dönüşümü için orijinal görüntü boyutunu hazırlıyoruz.
    target_sizes = torch.tensor([[height, width]])

    # İşlenen kare sayısını tutuyoruz.
    frame_count = 0

    # Model inference sürelerini saklıyoruz.
    inference_times = []

    # Detection pipeline sürelerini saklıyoruz.
    processing_times = []

    # Kare bazlı detection FPS değerlerini saklıyoruz.
    fps_values = []

    # Model bilgilerini terminalde gösteriyoruz.
    print("\n========== MODEL ==========")
    print("Model:", MODEL_NAME)
    print("Device: CPU")
    print("Object Queries:", model.config.num_queries)
    print("Image Size:", IMAGE_SIZE)
    print("Confidence Threshold:", CONFIDENCE_THRESHOLD)

    # Video bilgilerini terminalde gösteriyoruz.
    print("\n========== VIDEO ==========")
    print("Video:", INPUT_VIDEO)
    print("Resolution:", width, "x", height)
    print("Video FPS:", video_fps)
    print("Total Frames:", total_frames)

    # Toplam video işleme süresini başlatıyoruz.
    total_start = time.perf_counter()

    print("\n========== VIDEO PROCESSING ==========")

    try:

        while True:

            # ====================================================
            # OPENCV İLE VİDEO KARELERİNİN İŞLENMESİ
            # ====================================================

            # Videodan sıradaki kareyi okuyoruz.
            success, frame = cap.read()

            # Video bittiğinde döngüden çıkıyoruz.
            if not success:
                break

            # İşlenen kare sayısını artırıyoruz.
            frame_count += 1

            # Detection pipeline süresini başlatıyoruz.
            processing_start = time.perf_counter()

            # OpenCV görüntüsünü BGR formatından RGB formatına dönüştürüyoruz.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Görüntüyü RT-DETR modelinin beklediği formata dönüştürüyoruz.
            inputs = processor(
                images=rgb_frame,
                size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
                return_tensors="pt",
            )


            # ====================================================
            # RT-DETR İLE NESNE TESPİTİ, INFERENCE SÜRESİ VE FPS HESAPLAMA
            # ====================================================

            # Model inference süresini başlatıyoruz.
            inference_start = time.perf_counter()

            # Gradient hesaplamadan nesne tespiti gerçekleştiriyoruz.
            with torch.inference_mode():
                outputs = model(**inputs)

            # Model inference süresini hesaplıyoruz.
            inference_time = time.perf_counter() - inference_start

            # Ham model çıktılarını gerçek görüntü koordinatlarına dönüştürüyoruz.
            result = processor.post_process_object_detection(
                outputs,
                threshold=CONFIDENCE_THRESHOLD,
                target_sizes=target_sizes,
            )[0]

            # Preprocessing, inference ve post-processing süresini hesaplıyoruz.
            processing_time = time.perf_counter() - processing_start

            # Detection pipeline FPS değerini hesaplıyoruz.
            fps = 1.0 / processing_time

            # Performans değerlerini listelere ekliyoruz.
            inference_times.append(inference_time)
            processing_times.append(processing_time)
            fps_values.append(fps)

            # Tespit edilen nesne sayısını alıyoruz.
            detection_count = len(result["scores"])

            # Kare bazlı performans bilgilerini terminalde gösteriyoruz.
            print(
                f"Frame: {frame_count}/{total_frames} | "
                f"Objects: {detection_count} | "
                f"Inference: {inference_time * 1000:.2f} ms | "
                f"Detection FPS: {fps:.2f}"
            )


            # ====================================================
            # DETECTION SONUÇLARININ GÖRSELLEŞTİRİLMESİ
            # VE VİDEO OLARAK KAYDEDİLMESİ
            # ====================================================

            # Tespit edilen bütün nesneleri dolaşıyoruz.
            for score, label, box in zip(
                result["scores"],
                result["labels"],
                result["boxes"],
            ):

                # Bounding box koordinatlarını alıyoruz.
                x1, y1, x2, y2 = map(int, box.tolist())

                # Bounding box koordinatlarını görüntü sınırlarında tutuyoruz.
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                # Tahmin edilen nesnenin sınıf ismini alıyoruz.
                class_name = model.config.id2label[label.item()]

                # Sınıf ve confidence bilgisini oluşturuyoruz.
                text = f"{class_name} {score.item():.2f}"

                # Bounding box'ı görüntü üzerine çiziyoruz.
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                # Sınıf ve confidence bilgisini görüntü üzerine yazıyoruz.
                cv2.putText(
                    frame,
                    text,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            # Performans bilgilerinin arka planını oluşturuyoruz.
            cv2.rectangle(frame, (0, 0), (400, 115), (0, 0, 0), -1)

            # Görüntü üzerine yazılacak performans bilgilerini hazırlıyoruz.
            information = [
                "RT-DETR-R18",
                f"Detection FPS: {fps:.2f}",
                f"Inference: {inference_time * 1000:.1f} ms",
                f"Objects: {detection_count}",
            ]

            # Performans bilgilerini görüntü üzerine yazıyoruz.
            for index, text in enumerate(information):

                cv2.putText(
                    frame,
                    text,
                    (15, 25 + index * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

            # İşlenen kareyi çıktı videosuna ekliyoruz.
            writer.write(frame)

    finally:

        # Girdi videosunu kapatıyoruz.
        cap.release()

        # Çıktı videosunu tamamlayıp kapatıyoruz.
        writer.release()


    # ========================================================
    # RT-DETR PERFORMANS ANALİZİ VE FPS GRAFİKLERİNİN OLUŞTURULMASI
    # ========================================================

    # Toplam video işleme süresini hesaplıyoruz.
    total_time = time.perf_counter() - total_start

    # Hiç kare işlenmemişse performans analizini durduruyoruz.
    if frame_count == 0:
        raise RuntimeError("İşlenebilir video karesi bulunamadı.")

    # Ortalama model inference süresini hesaplıyoruz.
    average_inference = sum(inference_times) / frame_count

    # Ortalama detection pipeline süresini hesaplıyoruz.
    average_processing = sum(processing_times) / frame_count

    # Yalnızca model inference FPS değerini hesaplıyoruz.
    inference_fps = frame_count / sum(inference_times)

    # Detection pipeline FPS değerini hesaplıyoruz.
    detection_fps = frame_count / sum(processing_times)

    # Video okuma, detection, çizim ve kayıt dahil FPS değerini hesaplıyoruz.
    end_to_end_fps = frame_count / total_time

    # Genel performans sonuçlarını terminalde gösteriyoruz.
    print("\n========== PERFORMANCE ==========")

    print("Total Processed Frames:", frame_count)
    print(f"Total Processing Time: {total_time:.2f} sec")
    print(f"Average Inference Time: {average_inference * 1000:.2f} ms")
    print(f"Average Detection Time: {average_processing * 1000:.2f} ms")
    print(f"Input Video FPS: {video_fps:.2f}")
    print(f"Inference FPS: {inference_fps:.2f}")
    print(f"Detection FPS: {detection_fps:.2f}")
    print(f"End-to-End FPS: {end_to_end_fps:.2f}")

    # Sistemin kaynak videoyu gerçek zamanlı işleyip işleyemediğini kontrol ediyoruz.
    if end_to_end_fps >= video_fps:
        print("Real-Time Processing: YES")
    else:
        print("Real-Time Processing: NO")

    # Grafikler için kare indekslerini oluşturuyoruz.
    frames = range(1, frame_count + 1)

    # Inference sürelerini milisaniyeye dönüştürüyoruz.
    inference_ms = [value * 1000 for value in inference_times]

    # İki performans grafiği oluşturuyoruz.
    figure, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Kare bazlı inference sürelerini çiziyoruz.
    axes[0].plot(frames, inference_ms, color="royalblue")

    # Ortalama inference süresini referans çizgisi olarak ekliyoruz.
    axes[0].axhline(
        average_inference * 1000,
        color="red",
        linestyle="--",
        label="Average Inference Time",
    )

    # Inference grafiğinin başlık ve eksenlerini oluşturuyoruz.
    axes[0].set_title("RT-DETR Inference Time")
    axes[0].set_xlabel("Frame")
    axes[0].set_ylabel("Inference Time (ms)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Kare bazlı detection FPS değerlerini çiziyoruz.
    axes[1].plot(frames, fps_values, color="seagreen")

    # Genel detection FPS değerini referans çizgisi olarak ekliyoruz.
    axes[1].axhline(
        detection_fps,
        color="red",
        linestyle="--",
        label="Average Detection FPS",
    )

    # Kaynak videonun FPS değerini referans çizgisi olarak ekliyoruz.
    axes[1].axhline(
        video_fps,
        color="orange",
        linestyle=":",
        label="Input Video FPS",
    )

    # FPS grafiğinin başlık ve eksenlerini oluşturuyoruz.
    axes[1].set_title("RT-DETR Detection FPS")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("FPS")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Grafiklerin yerleşimini düzenliyoruz.
    plt.tight_layout()

    # Performans grafiklerini kaydediyoruz.
    plt.savefig(PERFORMANCE_PLOT, dpi=200)

    # Grafik penceresini kapatıyoruz.
    plt.close(figure)

    # Çıktı dosyalarını terminalde gösteriyoruz.
    print("\n========== PROJECT COMPLETED ==========")
    print("Detection Video:", OUTPUT_VIDEO)
    print("Performance Plot:", PERFORMANCE_PLOT)


# Program doğrudan çalıştırıldığında projeyi başlatıyoruz.
if __name__ == "__main__":
    main()