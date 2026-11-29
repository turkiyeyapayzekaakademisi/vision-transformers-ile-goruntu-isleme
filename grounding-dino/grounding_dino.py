# ============================================================
# KÜTÜPHANELER
# ============================================================

# Model inference ve tensor işlemleri için kullanılır.
import torch

# Görüntü dosyasını okumak için kullanılır.
from PIL import Image

# Detection sonuçlarını görselleştirmek için kullanılır.
import matplotlib.pyplot as plt

# Bounding box çizmek için kullanılır.
from matplotlib.patches import Rectangle

# Dosya ve klasör işlemleri için kullanılır.
from pathlib import Path

# Prompt'u dosya ismine dönüştürmek için kullanılır.
import re

# Pretrained Grounding DINO modelini ve processor'ı yüklemek için kullanılır.
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# Proje ayarlarını config dosyasından alıyoruz.
from config import *


def main():

    # ========================================================
    # PRETRAINED GROUNDING DINO MODELİNİN HAZIRLANMASI
    # ========================================================

    # Çıktı klasörünü oluşturuyoruz.
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Girdi görüntüsünün varlığını kontrol ediyoruz.
    if not Path(INPUT_IMAGE).exists():
        raise FileNotFoundError(f"{INPUT_IMAGE} bulunamadı.")

    # Pretrained Grounding DINO processor'ını yüklüyoruz.
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # Pretrained Grounding DINO modelini CPU üzerinde yüklüyoruz.
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_NAME
    ).to("cpu")

    # Modeli evaluation moduna geçiriyoruz.
    model.eval()

    # Model bilgilerini terminalde gösteriyoruz.
    print("\n========== MODEL ==========")
    print("Model:", MODEL_NAME)
    print("Device: CPU")
    print("Box Threshold:", BOX_THRESHOLD)
    print("Text Threshold:", TEXT_THRESHOLD)


    # ========================================================
    # GÖRÜNTÜ VE KULLANICI PROMPT'UNUN HAZIRLANMASI
    # ========================================================

    # Girdi görüntüsünü RGB formatında açıyoruz.
    image = Image.open(INPUT_IMAGE).convert("RGB")

    # Bounding box dönüşümü için orijinal görüntü boyutunu hazırlıyoruz.
    target_sizes = [(image.height, image.width)]

    # Arama sayacını oluşturuyoruz.
    search_count = 0

    # Görüntü bilgilerini terminalde gösteriyoruz.
    print("\n========== IMAGE ==========")
    print("Image:", INPUT_IMAGE)
    print("Image Size:", image.size)

    # Kullanıcıya programın kullanımını açıklıyoruz.
    print("\n========== GROUNDING DINO SEARCH ==========")
    print("Aramak istediğiniz nesneyi İngilizce olarak yazın.")
    print("Birden fazla nesneyi nokta ile ayırabilirsiniz.")
    print("Programdan çıkmak için 'exit' yazın.")


    # Kullanıcı yeni arama yaptıkça döngüyü sürdürüyoruz.
    while True:

        # Kullanıcıdan metinsel arama ifadesini alıyoruz.
        prompt = input("\nAramak istediğiniz nesne: ").strip().lower()

        # Kullanıcı exit yazarsa programı sonlandırıyoruz.
        if prompt == "exit":
            print("Program sonlandırıldı.")
            break

        # Boş arama ifadelerini atlıyoruz.
        if not prompt:
            continue

        # Prompt'un nokta ile bitmesini sağlıyoruz.
        if not prompt.endswith("."):
            prompt += "."

        # Arama sayısını artırıyoruz.
        search_count += 1


        # ====================================================
        # GROUNDING DINO İLE PROMPT TABANLI NESNE TESPİTİ
        # ====================================================

        # Görüntüyü ve metinsel prompt'u tensor formatına dönüştürüyoruz.
        inputs = processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        )

        # Model girdilerini terminalde gösteriyoruz.
        print("\n========== MODEL INPUT ==========")
        print("Prompt:", prompt)
        print("Pixel Values Shape:", tuple(inputs["pixel_values"].shape))
        print("Input IDs Shape:", tuple(inputs["input_ids"].shape))

        # Gradient hesaplamadan inference gerçekleştiriyoruz.
        with torch.inference_mode():
            outputs = model(**inputs)

        # Ham model çıktılarının boyutlarını gösteriyoruz.
        print("\n========== RAW MODEL OUTPUT ==========")
        print("Logits Shape:", tuple(outputs.logits.shape))
        print("Bounding Boxes Shape:", tuple(outputs.pred_boxes.shape))


        # ====================================================
        # DETECTION SONUÇLARININ İŞLENMESİ
        # ====================================================

        # Ham model çıktılarını final detection sonuçlarına dönüştürüyoruz.
        result = processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=target_sizes,
        )[0]

        # Nesne eşleşme skorlarını alıyoruz.
        scores = result["scores"]

        # Nesnelerin metinsel etiketlerini alıyoruz.
        labels = result["text_labels"]

        # Nesnelerin bounding box koordinatlarını alıyoruz.
        boxes = result["boxes"]

        # Tespit edilen toplam nesne sayısını hesaplıyoruz.
        detection_count = len(scores)

        # Detection sonuçlarını terminalde gösteriyoruz.
        print("\n========== DETECTIONS ==========")
        print("Detection Count:", detection_count)

        # Nesne bulunamadığında kullanıcıya bilgi veriyoruz.
        if detection_count == 0:
            print("Eşik değerini geçen nesne bulunamadı.")

        # Tespit edilen bütün nesneleri dolaşıyoruz.
        for index, (score, label, box) in enumerate(
            zip(scores, labels, boxes),
            start=1,
        ):

            # Bounding box koordinatlarını yuvarlıyoruz.
            coordinates = [round(value, 1) for value in box.tolist()]

            # Detection sonucunu terminalde gösteriyoruz.
            print(
                f"{index}. {label} | "
                f"Score: {score.item():.4f} | "
                f"Box: {coordinates}"
            )


        # ====================================================
        # DETECTION SONUÇLARININ GÖRSELLEŞTİRİLMESİ
        # VE KAYDEDİLMESİ
        # ====================================================

        # Detection görseli için figure oluşturuyoruz.
        figure, axis = plt.subplots(figsize=(14, 8))

        # Orijinal görüntüyü gösteriyoruz.
        axis.imshow(image)

        # Tespit edilen bütün nesneleri dolaşıyoruz.
        for score, label, box in zip(scores, labels, boxes):

            # Bounding box koordinatlarını alıyoruz.
            x1, y1, x2, y2 = box.tolist()

            # Bounding box genişliğini hesaplıyoruz.
            width = x2 - x1

            # Bounding box yüksekliğini hesaplıyoruz.
            height = y2 - y1

            # Bounding box oluşturuyoruz.
            rectangle = Rectangle(
                (x1, y1),
                width,
                height,
                fill=False,
                edgecolor="red",
                linewidth=2,
            )

            # Bounding box'ı görüntüye ekliyoruz.
            axis.add_patch(rectangle)

            # Nesne etiketi ve eşleşme skorunu görüntüye yazıyoruz.
            axis.text(
                x1,
                max(0, y1 - 5),
                f"{label} {score.item():.2f}",
                fontsize=10,
                color="white",
                backgroundcolor="red",
            )

        # Arama ifadesini ve detection sayısını başlıkta gösteriyoruz.
        axis.set_title(
            f"Prompt: {prompt}\n"
            f"Detections: {detection_count}"
        )

        # Görüntünün orijinal koordinat sınırlarını koruyoruz.
        axis.set_xlim(0, image.width)
        axis.set_ylim(image.height, 0)

        # Koordinat eksenlerini kapatıyoruz.
        axis.axis("off")

        # Grafik yerleşimini düzenliyoruz.
        figure.tight_layout()

        # Prompt içindeki özel karakterleri dosya ismine uygun hale getiriyoruz.
        filename = re.sub(r"[^a-z0-9]+", "_", prompt).strip("_")[:80]

        # Prompt dosya adına dönüştürülemezse varsayılan isim kullanıyoruz.
        filename = filename or "search"

        # Arama numarası ve prompt ile çıktı dosyasının yolunu oluşturuyoruz.
        save_path = Path(OUTPUT_DIR) / f"{search_count:03d}_{filename}.png"

        # Önceki çalıştırmalardaki aynı isimli dosyaların üzerine yazılmasını önlüyoruz.
        while save_path.exists():
            search_count += 1
            save_path = Path(OUTPUT_DIR) / f"{search_count:03d}_{filename}.png"

        # Detection sonucunu kaydediyoruz.
        figure.savefig(
            save_path,
            dpi=200,
            bbox_inches="tight",
        )

        # Kaydedilen dosyanın yolunu terminalde gösteriyoruz.
        print("\nSaved:", save_path)

        # Ayar aktifse detection görselini ekranda gösteriyoruz.
        if SHOW_IMAGE:
            plt.show()

        # Grafik penceresini kapatıyoruz.
        plt.close(figure)


# Program doğrudan çalıştırıldığında projeyi başlatıyoruz.
if __name__ == "__main__":
    main()