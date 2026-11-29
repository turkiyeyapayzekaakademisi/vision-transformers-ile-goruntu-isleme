# ============================================================
# MODEL AYARLARI
# ============================================================

# Pretrained Grounding DINO Tiny modelini kullanıyoruz.
MODEL_NAME = "IDEA-Research/grounding-dino-tiny"


# ============================================================
# GÖRÜNTÜ AYARLARI
# ============================================================

# Nesne tespiti yapılacak girdi görüntüsüdür.
INPUT_IMAGE = "input.png"


# ============================================================
# DETECTION AYARLARI
# ============================================================

# Nesne tahminlerinin kabul edilmesi için gereken minimum skordur.
BOX_THRESHOLD = 0.30

# Nesne ile metin token'larının eşleşmesi için kullanılan eşik değeridir.
TEXT_THRESHOLD = 0.25


# ============================================================
# ÇIKTI AYARLARI
# ============================================================

# Detection sonuçlarının kaydedileceği klasördür.
OUTPUT_DIR = "outputs"

# Detection sonucunun grafik penceresinde gösterilmesini sağlar.
SHOW_IMAGE = True