# Dosya yollarını platformdan bağımsız yönetmek için Path sınıfını alıyoruz.
from pathlib import Path

# Projenin ana klasörünü bu dosyanın konumundan belirliyoruz.
BASE_DIR = Path(__file__).resolve().parent
# MiDaS ile eğitilmiş DPT-Hybrid checkpoint'ini seçiyoruz.
MODEL_NAME = "Intel/dpt-hybrid-midas"
# Modelin beklediği kare giriş çözünürlüğünü belirliyoruz.
IMAGE_SIZE = 384
# Derinlik tahmini yapılacak görüntünün yolunu belirliyoruz.
INPUT_IMAGE = BASE_DIR / "input.png"
# Tüm sonuçların kaydedileceği klasörü belirliyoruz.
OUTPUT_DIR = BASE_DIR / "outputs"
# Renkli derinlik haritası için inferno renk paletini seçiyoruz.
COLORMAP = "inferno"
# 3D grafikte uzun kenarda kullanılacak yaklaşık örnek sayısını sınırlıyoruz.
SURFACE_MAX_SIZE = 160
# Mouse ile piksel seçimi penceresini açmayı etkinleştiriyoruz.
INTERACTIVE = True
