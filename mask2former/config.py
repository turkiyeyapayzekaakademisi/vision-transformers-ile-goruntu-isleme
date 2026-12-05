# ============================================================
# MODEL AYARLARI
# ============================================================

# COCO Instance üzerinde eğitilmiş Swin-Tiny tabanlı modeldir.
INSTANCE_MODEL_NAME = "facebook/mask2former-swin-tiny-coco-instance"

# COCO Panoptic üzerinde eğitilmiş Swin-Tiny tabanlı modeldir.
PANOPTIC_MODEL_NAME = "facebook/mask2former-swin-tiny-coco-panoptic"

# CPU üzerinde hesaplama maliyetini azaltmak için kısa kenar hedefidir.
SHORTEST_EDGE = 640

# Yeniden boyutlandırılan görüntünün uzun kenar üst sınırıdır.
LONGEST_EDGE = 1024

# Segment tahminlerinin kabul edilmesi için kullanılan skor eşiğidir.
SCORE_THRESHOLD = 0.50

# Maske skorlarının ikili maskeye dönüştürülme eşiğidir.
MASK_THRESHOLD = 0.50

# Panoptic post-processing sırasında kullanılan maske alanı eşiğidir.
OVERLAP_THRESHOLD = 0.80

# ============================================================
# GÖRÜNTÜ VE ÇIKTI AYARLARI
# ============================================================

# Segmentation yapılacak girdi görüntüsüdür.
INPUT_IMAGE = "input.png"

# Çıktıların kaydedileceği klasördür.
OUTPUT_DIR = "outputs"

# Renkli maskenin orijinal görüntü üzerindeki ağırlığıdır.
OVERLAY_ALPHA = 0.50
