# ============================================================
# KÜTÜPHANELER
# ============================================================

# Model inference ve tensor işlemleri için kullanılır.
import torch

# Piksel bazlı maske işlemleri için kullanılır.
import numpy as np

# Görüntü dosyalarını okumak ve kaydetmek için kullanılır.
from PIL import Image

# Karşılaştırma görselini oluşturmak için kullanılır.
import matplotlib.pyplot as plt

# Her segment için farklı RGB renkleri üretmek için kullanılır.
from colorsys import hsv_to_rgb

# Dosya ve klasör yollarını yönetmek için kullanılır.
from pathlib import Path

# Pretrained modelleri ve image processor'ları yüklemek için kullanılır.
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

# Proje ayarlarını config dosyasından alıyoruz.
from config import (
    INSTANCE_MODEL_NAME, PANOPTIC_MODEL_NAME, SHORTEST_EDGE,
    LONGEST_EDGE, SCORE_THRESHOLD, MASK_THRESHOLD, OVERLAP_THRESHOLD,
    INPUT_IMAGE, OUTPUT_DIR, OVERLAY_ALPHA,
)


# ============================================================
# ORTAK GÖRSELLEŞTİRME FONKSİYONLARI
# ============================================================

def segment_color(segment_id):

    # Segment ID'sine göre tekrarlanabilir bir renk oluşturuyoruz.
    hue = (int(segment_id) * 0.61803398875) % 1.0
    rgb = hsv_to_rgb(hue, 0.75, 0.95)
    return np.array(rgb) * 255


def render_segments(image, segments):

    # Orijinal görüntüyü NumPy formatına dönüştürüyoruz.
    original = np.asarray(image, dtype=np.uint8)

    # Atanmamış pikseller için siyah bir maske oluşturuyoruz.
    colored_mask = np.zeros_like(original)
    valid_pixels = np.zeros(original.shape[:2], dtype=bool)

    # Çakışmalarda yüksek skorlu instance maskesinin üstte kalmasını sağlıyoruz.
    ordered = sorted(segments, key=lambda item: item["score"])

    # Her segmentin piksellerini kendisine ait renkle boyuyoruz.
    for segment in ordered:
        pixels = segment["mask"]
        colored_mask[pixels] = segment_color(segment["id"]).astype(np.uint8)
        valid_pixels |= pixels

    # Yalnızca maskelenmiş piksellerde orijinal görüntü ile rengi birleştiriyoruz.
    overlay = original.copy()
    overlay[valid_pixels] = np.round(
        (1 - OVERLAY_ALPHA) * original[valid_pixels]
        + OVERLAY_ALPHA * colored_mask[valid_pixels]
    ).astype(np.uint8)

    # Renkli maske ve overlay görüntülerini döndürüyoruz.
    return colored_mask, overlay


def print_segments(segments, title):

    # Segment sayısını ve her segmentin bilgilerini gösteriyoruz.
    print(f"\n========== {title} ==========")
    print("Total Segments:", len(segments))
    for segment in segments:
        print(
            f"ID: {segment['id']:>3} | Class: {segment['label']:<22} | "
            f"Type: {segment['type']:<5} | Score: {segment['score']:.4f}"
        )


def main():

    # ========================================================
    # PROJE ALTYAPISI VE PRETRAINED MASK2FORMER MODELLERİNİN HAZIRLANMASI
    # ========================================================

    # Dosya yollarını script'in bulunduğu klasöre göre belirliyoruz.
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / INPUT_IMAGE
    output_dir = project_dir / OUTPUT_DIR

    # Girdi dosyasının varlığını kontrol ediyoruz.
    if not input_path.is_file():
        raise FileNotFoundError(f"{input_path} bulunamadı.")

    # Çıktı klasörünü oluşturuyoruz.
    output_dir.mkdir(parents=True, exist_ok=True)

    # İki görevin processor'larını yüklüyoruz.
    instance_processor = AutoImageProcessor.from_pretrained(INSTANCE_MODEL_NAME)
    panoptic_processor = AutoImageProcessor.from_pretrained(PANOPTIC_MODEL_NAME)

    # Instance segmentation modelini CPU üzerinde yüklüyoruz.
    instance_model = Mask2FormerForUniversalSegmentation.from_pretrained(INSTANCE_MODEL_NAME).to("cpu")
    instance_model.eval()

    # Instance checkpoint'inin sınıf isimlerini Things listesi olarak saklıyoruz.
    instance_labels = dict(instance_model.config.id2label)
    thing_names = set(instance_labels.values())

    # Model ve görev bilgilerini gösteriyoruz.
    print("\n========== MODEL ==========")
    print("Device: CPU")
    print("Instance Model:", INSTANCE_MODEL_NAME)
    print("Panoptic Model:", PANOPTIC_MODEL_NAME)
    print("Instance Classes:", instance_model.config.num_labels)
    print("Mask Queries:", instance_model.config.num_queries)
    print("Training: NO")

    # ========================================================
    # GÖRÜNTÜNÜN MODEL İÇİN HAZIRLANMASI
    # ========================================================

    # Girdi görüntüsünü RGB formatında açıyoruz.
    with Image.open(input_path) as source:
        image = source.convert("RGB")

    # Maskelerin orijinal görüntü çözünürlüğüne dönüştürülmesi için boyutu alıyoruz.
    target_sizes = [(image.height, image.width)]

    # Her iki processor için aynı yeniden boyutlandırma ayarlarını kullanıyoruz.
    resize_size = {"shortest_edge": SHORTEST_EDGE, "longest_edge": LONGEST_EDGE}

    # Görüntüyü her checkpoint'in kendi processor'ı ile hazırlıyoruz.
    instance_inputs = instance_processor(images=image, size=resize_size, return_tensors="pt")
    panoptic_inputs = panoptic_processor(images=image, size=resize_size, return_tensors="pt")

    # Model giriş boyutlarını terminalde gösteriyoruz.
    print("\n========== MODEL INPUT ==========")
    print("Image Size:", image.size)
    print("Instance Pixel Values:", tuple(instance_inputs["pixel_values"].shape))
    print("Panoptic Pixel Values:", tuple(panoptic_inputs["pixel_values"].shape))

    # ========================================================
    # MASK2FORMER İLE INSTANCE SEGMENTATION
    # ========================================================

    # Gradient hesaplamadan instance segmentation yapıyoruz.
    with torch.inference_mode():
        instance_outputs = instance_model(**instance_inputs)

    # Her query için sınıf skorlarını ve maske skorlarını inceliyoruz.
    print("\n========== INSTANCE RAW OUTPUT ==========")
    print("Class Queries Logits:", tuple(instance_outputs.class_queries_logits.shape))
    print("Mask Queries Logits:", tuple(instance_outputs.masks_queries_logits.shape))

    # Her nesne için ayrı bir ikili maske elde ediyoruz.
    instance_result = instance_processor.post_process_instance_segmentation(
        instance_outputs,
        threshold=SCORE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
        target_sizes=target_sizes,
        return_binary_maps=True,
    )[0]

    # Her instance'ın maske, ID, sınıf ve skor bilgilerini saklıyoruz.
    instance_segments = []
    instance_maps = instance_result["segmentation"]
    if instance_maps is not None and instance_result["segments_info"]:
        for binary_mask, info in zip(instance_maps, instance_result["segments_info"]):
            instance_segments.append({
                "id": int(info["id"]),
                "label": instance_labels[int(info["label_id"])],
                "type": "Thing",
                "score": float(info["score"]),
                "mask": binary_mask.detach().cpu().numpy().astype(bool),
            })

    # Instance sonuçlarını terminalde gösteriyoruz.
    print_segments(instance_segments, "INSTANCE SEGMENTATION")

    # CPU RAM kullanımını azaltmak için ilk modelin referanslarını kaldırıyoruz.
    del instance_model, instance_outputs, instance_inputs, instance_result, instance_maps

    # ========================================================
    # MASK2FORMER İLE PANOPTIC SEGMENTATION
    # ========================================================

    # Panoptic modelini ilk modelden sonra CPU üzerinde yüklüyoruz.
    panoptic_model = Mask2FormerForUniversalSegmentation.from_pretrained(PANOPTIC_MODEL_NAME).to("cpu")
    panoptic_model.eval()

    # Panoptic checkpoint'inin kendi sınıf ID eşleşmelerini alıyoruz.
    panoptic_labels = dict(panoptic_model.config.id2label)

    # COCO Panoptic modelinde 0-79 arasındaki ID'ler Things sınıflarıdır.
    # 80-132 arasındaki ID'ler Stuff sınıflarıdır.
    stuff_ids = set(range(80, 133))

    # Gradient hesaplamadan panoptic segmentation yapıyoruz.
    with torch.inference_mode():
        panoptic_outputs = panoptic_model(**panoptic_inputs)

    # Panoptic modelin ham çıktı boyutlarını inceliyoruz.
    print("\n========== PANOPTIC RAW OUTPUT ==========")
    print("Panoptic Classes:", panoptic_model.config.num_labels)
    print("Class Queries Logits:", tuple(panoptic_outputs.class_queries_logits.shape))
    print("Mask Queries Logits:", tuple(panoptic_outputs.masks_queries_logits.shape))

    # Things ve Stuff segmentlerini içeren tek bir segment ID haritası elde ediyoruz.
    panoptic_result = panoptic_processor.post_process_panoptic_segmentation(
        panoptic_outputs,
        threshold=SCORE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
        overlap_mask_area_threshold=OVERLAP_THRESHOLD,
        label_ids_to_fuse=stuff_ids,
        target_sizes=target_sizes,
    )[0]

    # Panoptic segment ID haritasını NumPy formatına dönüştürüyoruz.
    panoptic_segments = []
    if panoptic_result["segmentation"] is not None:
        segment_map = panoptic_result["segmentation"].detach().cpu().numpy()

        # Aynı Stuff ID'sinin birden fazla kez listelenmesini önlüyoruz.
        seen_ids = set()
        for info in panoptic_result["segments_info"]:
            segment_id = int(info["id"])
            if segment_id in seen_ids:
                continue
            seen_ids.add(segment_id)

            # Her segmentin sınıfını ve piksel maskesini oluşturuyoruz.
            label_id = int(info["label_id"])
            pixels = segment_map == segment_id
            if not pixels.any():
                continue
            panoptic_segments.append({
                "id": segment_id,
                "label": panoptic_labels[label_id],
                "type": "Stuff" if label_id in stuff_ids else "Thing",
                "score": float(info["score"]),
                "mask": pixels,
            })

    # Panoptic sonuçlarını terminalde gösteriyoruz.
    print_segments(panoptic_segments, "PANOPTIC SEGMENTATION")

    # Model çıktılarına ait referansları kaldırıyoruz.
    del panoptic_model, panoptic_outputs, panoptic_inputs

    # ========================================================
    # SEGMENTATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ VE KARŞILAŞTIRILMASI
    # ========================================================

    # Instance ve panoptic için renkli maske ve overlay oluşturuyoruz.
    instance_mask, instance_overlay = render_segments(image, instance_segments)
    panoptic_mask, panoptic_overlay = render_segments(image, panoptic_segments)

    # Dört temel çıktı görüntüsünü PNG formatında kaydediyoruz.
    Image.fromarray(instance_mask).save(output_dir / "instance_mask.png")
    Image.fromarray(instance_overlay).save(output_dir / "instance_overlay.png")
    Image.fromarray(panoptic_mask).save(output_dir / "panoptic_mask.png")
    Image.fromarray(panoptic_overlay).save(output_dir / "panoptic_overlay.png")

    # Orijinal görüntüyü ve iki overlay sonucunu yan yana gösteriyoruz.
    figure, axes = plt.subplots(1, 3, figsize=(21, 7))
    panels = [
        (image, "Original Image", []),
        (instance_overlay, f"Instance Segmentation ({len(instance_segments)})", instance_segments),
        (panoptic_overlay, f"Panoptic Segmentation ({len(panoptic_segments)})", panoptic_segments),
    ]

    # Karşılaştırma görselinde segmentlerin sınıfını ve ID'sini yazıyoruz.
    for axis, (panel, title, segments) in zip(axes, panels):
        axis.imshow(panel)
        axis.set_title(title)
        axis.axis("off")

        # Yazıları her maskenin içindeki temsili bir piksele yerleştiriyoruz.
        for segment in segments:
            y, x = np.nonzero(segment["mask"])
            if len(x) == 0:
                continue
            center = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
            axis.text(
                x[center], y[center], f"{segment['label']} #{segment['id']}",
                color="white", fontsize=7, ha="center", va="center",
                bbox={"facecolor": "black", "alpha": 0.60, "pad": 1, "edgecolor": "none"},
            )

    # Karşılaştırma görselini kaydediyoruz.
    figure.tight_layout()
    figure.savefig(output_dir / "segmentation_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    # Çıktı dosyalarının konumunu gösteriyoruz.
    print("\n========== PROJECT COMPLETED ==========")
    for filename in ["instance_mask.png", "instance_overlay.png", "panoptic_mask.png",
                     "panoptic_overlay.png", "segmentation_comparison.png"]:
        print(output_dir / filename)


# Program doğrudan çalıştırıldığında projeyi başlatıyoruz.
if __name__ == "__main__":
    main()
