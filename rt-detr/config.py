# ============================================================
# MODEL AYARLARI
# ============================================================

# COCO üzerinde pretrained RT-DETR ResNet-18 modelidir.
MODEL_NAME = "PekingU/rtdetr_r18vd"

# Modele gönderilecek görüntünün genişlik ve yüksekliğidir.
IMAGE_SIZE = 640

# Minimum nesne tespit güven skorudur.
CONFIDENCE_THRESHOLD = 0.50


# ============================================================
# VİDEO AYARLARI
# ============================================================

# Nesne tespiti yapılacak girdi videosudur.
INPUT_VIDEO = "input.mp4"

# Nesne tespiti sonucunun kaydedileceği video dosyasıdır.
OUTPUT_VIDEO = "outputs/rt_detr_detection.mp4"


# ============================================================
# ÇIKTI AYARLARI
# ============================================================

# Çıktıların kaydedileceği klasördür.
OUTPUT_DIR = "outputs"

# Performans grafiklerinin kaydedileceği dosyadır.
PERFORMANCE_PLOT = "outputs/rt_detr_performance.png"