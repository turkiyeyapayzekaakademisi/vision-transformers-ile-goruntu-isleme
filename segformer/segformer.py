# ============================================================
# KÜTÜPHANELER
# ============================================================

# Model inference ve tensor işlemleri için kullanılır.
import torch

# Segmentation logits boyutunu değiştirmek için kullanılır.
import torch.nn.functional as F

# Piksel bazlı hesaplamalar için kullanılır.
import numpy as np

# Görüntü dosyalarını okumak ve kaydetmek için kullanılır.
from PIL import Image

# Segmentation sonuçlarını görselleştirmek için kullanılır.
import matplotlib.pyplot as plt

# Sınıfların renk açıklamalarını oluşturmak için kullanılır.
from matplotlib.patches import Patch

# Dosya ve klasör işlemleri için kullanılır.
from pathlib import Path

# Pretrained SegFormer modelini ve image processor'ı yüklemek için kullanılır.
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

# Proje ayarlarını config dosyasından alıyoruz.
from config import *


def main():

    # ========================================================
    # PROJE ALTYAPISI VE PRETRAINED SEGFORMER MODELİNİN HAZIRLANMASI
    # ========================================================

    # Çıktı klasörünü oluşturuyoruz.
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Girdi görüntüsünün varlığını kontrol ediyoruz.
    if not Path(INPUT_IMAGE).exists():
        raise FileNotFoundError(f"{INPUT_IMAGE} bulunamadı.")

    # Pretrained SegFormer image processor'ını yüklüyoruz.
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    # Pretrained SegFormer modelini CPU üzerinde yüklüyoruz.
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_NAME).to("cpu")

    # Modeli evaluation moduna geçiriyoruz.
    model.eval()

    # Modelin toplam parametre sayısını hesaplıyoruz.
    total_parameters = sum(p.numel() for p in model.parameters())

    # Modelin tahmin edebildiği sınıf sayısını alıyoruz.
    num_classes = model.config.num_labels

    # Modelin sınıf ID ve isim eşleşmelerini alıyoruz.
    id2label = model.config.id2label

    # Model bilgilerini terminalde gösteriyoruz.
    print("\n========== MODEL ==========")
    print("Model:", MODEL_NAME)
    print("Device: CPU")
    print("Total Parameters:", f"{total_parameters:,}")
    print("Number of Classes:", num_classes)
    print("Encoder Stages:", model.config.num_encoder_blocks)
    print("Hidden Sizes:", model.config.hidden_sizes)


    # ========================================================
    # GÖRÜNTÜNÜN MODEL İÇİN HAZIRLANMASI
    # ========================================================

    # Girdi görüntüsünü RGB formatında açıyoruz.
    image = Image.open(INPUT_IMAGE).convert("RGB")

    # Görüntünün orijinal genişlik ve yüksekliğini alıyoruz.
    width, height = image.size

    # Görüntüyü modelin beklediği tensor formatına dönüştürüyoruz.
    inputs = processor(
        images=image,
        size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
        return_tensors="pt",
    )

    # Görüntü ve tensor bilgilerini terminalde gösteriyoruz.
    print("\n========== MODEL INPUT ==========")
    print("Image:", INPUT_IMAGE)
    print("Original Image Size:", image.size)
    print("Pixel Values Shape:", tuple(inputs["pixel_values"].shape))


    # ========================================================
    # SEGFORMER İLE SEMANTIC SEGMENTATION
    # ========================================================

    # Gradient hesaplamadan inference gerçekleştiriyoruz.
    with torch.inference_mode():
        outputs = model(**inputs)

    # Modelin ürettiği ham sınıf skorlarını alıyoruz.
    logits = outputs.logits

    # Ham model çıktısının boyutunu gösteriyoruz.
    print("\n========== RAW MODEL OUTPUT ==========")
    print("Logits Shape:", tuple(logits.shape))


    # ========================================================
    # SEGMENTATION MASK'İN OLUŞTURULMASI
    # ========================================================

    # Logits tensor'unu orijinal görüntü boyutuna getiriyoruz.
    upsampled_logits = F.interpolate(
        logits,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )

    # Her piksel için en yüksek skora sahip sınıf ID'sini seçiyoruz.
    segmentation_mask = upsampled_logits.argmax(dim=1)[0]

    # Segmentation mask'i NumPy formatına dönüştürüyoruz.
    segmentation_mask = segmentation_mask.cpu().numpy()

    # Cityscapes renk paletini NumPy dizisine dönüştürüyoruz.
    palette = np.array(COLOR_PALETTE, dtype=np.uint8)

    # Her pikselin sınıf ID'sini ilgili RGB renk değerine dönüştürüyoruz.
    colored_mask = palette[segmentation_mask]

    # Renkli segmentation mask'i PIL görüntüsüne dönüştürüyoruz.
    mask_image = Image.fromarray(colored_mask)

    # Segmentation mask bilgilerini terminalde gösteriyoruz.
    print("\n========== SEGMENTATION MASK ==========")
    print("Upsampled Logits Shape:", tuple(upsampled_logits.shape))
    print("Segmentation Mask Shape:", segmentation_mask.shape)
    print("Colored Mask Shape:", colored_mask.shape)


    # ========================================================
    # SEGMENTATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ
    # VE PİKSEL BAZLI SINIF ANALİZİ
    # ========================================================

    # Renkli segmentation mask'i kaydediyoruz.
    mask_image.save(f"{OUTPUT_DIR}/segmentation_mask.png")

    # Orijinal görüntü ile renkli segmentation mask'i birleştiriyoruz.
    overlay = Image.blend(image, mask_image, OVERLAY_ALPHA)

    # Overlay görüntüsünü kaydediyoruz.
    overlay.save(f"{OUTPUT_DIR}/segmentation_overlay.png")

    # Görüntüde tahmin edilen sınıfları ve piksel sayılarını alıyoruz.
    class_ids, pixel_counts = np.unique(
        segmentation_mask,
        return_counts=True,
    )

    # Görüntüdeki toplam piksel sayısını hesaplıyoruz.
    total_pixels = segmentation_mask.size

    # Her sınıfın görüntü içerisindeki piksel yüzdesini hesaplıyoruz.
    percentages = pixel_counts / total_pixels * 100

    # Sınıfları piksel oranlarına göre büyükten küçüğe sıralıyoruz.
    sorted_indices = np.argsort(percentages)[::-1]

    # Sınıf ID'lerini sıralıyoruz.
    class_ids = class_ids[sorted_indices]

    # Piksel sayılarını sıralıyoruz.
    pixel_counts = pixel_counts[sorted_indices]

    # Piksel yüzdelerini sıralıyoruz.
    percentages = percentages[sorted_indices]

    # Tahmin edilen sınıfların isimlerini alıyoruz.
    class_names = [id2label[int(class_id)] for class_id in class_ids]

    # Tahmin edilen sınıfların RGB renklerini 0-1 aralığına getiriyoruz.
    class_colors = palette[class_ids] / 255.0

    # Piksel bazlı sınıf analizi sonuçlarını terminalde gösteriyoruz.
    print("\n========== CLASS DISTRIBUTION ==========")
    print("Total Pixels:", total_pixels)
    print("Detected Classes:", len(class_ids))

    # Her sınıfın piksel sayısını ve yüzdesini gösteriyoruz.
    for name, count, percentage in zip(class_names, pixel_counts, percentages):
        print(f"{name:<15} | Pixels: {count:>9,} | Area: %{percentage:.2f}")


    # --------------------------------------------------------
    # SEGMENTATION KARŞILAŞTIRMA GÖRSELİ
    # --------------------------------------------------------

    # Üç görüntüyü yan yana göstermek için figure oluşturuyoruz.
    figure, axes = plt.subplots(1, 3, figsize=(21, 8))

    # Orijinal görüntüyü gösteriyoruz.
    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    # Renkli segmentation mask'i gösteriyoruz.
    axes[1].imshow(mask_image)
    axes[1].set_title("Segmentation Mask")

    # Overlay görüntüsünü gösteriyoruz.
    axes[2].imshow(overlay)
    axes[2].set_title("Segmentation Overlay")

    # Tüm grafiklerin koordinat eksenlerini kapatıyoruz.
    for axis in axes:
        axis.axis("off")

    # Tahmin edilen sınıflar için renk açıklamalarını oluşturuyoruz.
    legend_items = [
        Patch(color=color, label=name)
        for name, color in zip(class_names, class_colors)
    ]

    # Sınıf renk açıklamalarını karşılaştırma görseline ekliyoruz.
    figure.legend(
        handles=legend_items,
        loc="lower center",
        ncol=5,
        fontsize=11,
    )

    # Renk açıklamaları için alt tarafta boşluk bırakıyoruz.
    figure.tight_layout(rect=[0, 0.15, 1, 1])

    # Karşılaştırma görselini kaydediyoruz.
    figure.savefig(
        f"{OUTPUT_DIR}/segmentation_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    # Grafik penceresini kapatıyoruz.
    plt.close(figure)


    # --------------------------------------------------------
    # PİKSEL BAZLI SINIF DAĞILIMI GRAFİĞİ
    # --------------------------------------------------------

    # Sınıf dağılımı için figure oluşturuyoruz.
    figure, axis = plt.subplots(figsize=(12, 8))

    # Her sınıfın piksel yüzdesini yatay bar grafiği olarak çiziyoruz.
    bars = axis.barh(
        class_names,
        percentages,
        color=class_colors,
    )

    # En yüksek piksel oranına sahip sınıfı üstte gösteriyoruz.
    axis.invert_yaxis()

    # Her bar üzerine yüzde değerini yazıyoruz.
    axis.bar_label(bars, fmt="%.2f%%", padding=5)

    # Grafiğin yatay eksen sınırını belirliyoruz.
    axis.set_xlim(0, max(percentages) * 1.20)

    # Grafik başlığı ve eksen açıklamalarını oluşturuyoruz.
    axis.set_title("SegFormer - Pixel-Based Class Distribution")
    axis.set_xlabel("Pixel Percentage (%)")
    axis.set_ylabel("Semantic Class")

    # Grafik yerleşimini düzenliyoruz.
    figure.tight_layout()

    # Sınıf dağılımı grafiğini kaydediyoruz.
    figure.savefig(
        f"{OUTPUT_DIR}/class_distribution.png",
        dpi=200,
        bbox_inches="tight",
    )

    # Grafik penceresini kapatıyoruz.
    plt.close(figure)

    # Projenin tamamlandığını terminalde gösteriyoruz.
    print("\n========== PROJECT COMPLETED ==========")
    print("Segmentation Mask:", f"{OUTPUT_DIR}/segmentation_mask.png")
    print("Segmentation Overlay:", f"{OUTPUT_DIR}/segmentation_overlay.png")
    print("Segmentation Comparison:", f"{OUTPUT_DIR}/segmentation_comparison.png")
    print("Class Distribution:", f"{OUTPUT_DIR}/class_distribution.png")


# Program doğrudan çalıştırıldığında projeyi başlatıyoruz.
if __name__ == "__main__":
    main()