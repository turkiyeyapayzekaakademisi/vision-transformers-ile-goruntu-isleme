# ============================================================
# MODEL AYARLARI
# ============================================================

# Cityscapes üzerinde pretrained SegFormer-B0 modelini kullanıyoruz.
MODEL_NAME = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

# Modele gönderilecek görüntünün genişlik ve yüksekliğidir.
IMAGE_SIZE = 1024


# ============================================================
# GÖRÜNTÜ AYARLARI
# ============================================================

# Semantic segmentation yapılacak girdi görüntüsüdür.
INPUT_IMAGE = "input.png"


# ============================================================
# GÖRSELLEŞTİRME AYARLARI
# ============================================================

# Segmentation mask'in overlay üzerindeki ağırlığıdır.
OVERLAY_ALPHA = 0.50

# Sonuçların kaydedileceği klasördür.
OUTPUT_DIR = "outputs"


# ============================================================
# CITYSCAPES RENK PALETİ
# ============================================================

# Her semantik sınıfa karşılık gelen RGB renk değerleridir.
COLOR_PALETTE = [
    (128, 64, 128),    # 0  - Road
    (244, 35, 232),    # 1  - Sidewalk
    (70, 70, 70),      # 2  - Building
    (102, 102, 156),   # 3  - Wall
    (190, 153, 153),   # 4  - Fence
    (153, 153, 153),   # 5  - Pole
    (250, 170, 30),    # 6  - Traffic Light
    (220, 220, 0),     # 7  - Traffic Sign
    (107, 142, 35),    # 8  - Vegetation
    (152, 251, 152),   # 9  - Terrain
    (70, 130, 180),    # 10 - Sky
    (220, 20, 60),     # 11 - Person
    (255, 0, 0),       # 12 - Rider
    (0, 0, 142),       # 13 - Car
    (0, 0, 70),        # 14 - Truck
    (0, 60, 100),      # 15 - Bus
    (0, 80, 100),      # 16 - Train
    (0, 0, 230),       # 17 - Motorcycle
    (119, 11, 32),     # 18 - Bicycle
]