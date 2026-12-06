# Proje dosyalarının konumunu işletim sisteminden bağımsız yönetmek için Path sınıfını içe aktarıyoruz.
from pathlib import Path

# Dosya yollarını proje klasörüne göre belirliyoruz.
# Bu Python dosyasının bulunduğu klasörü mutlak yol olarak alıyoruz.
ROOT = Path(__file__).resolve().parent
# Hugging Face üzerinden yüklenecek hafif SAM 2.1 checkpoint'ini belirliyoruz.
MODEL_NAME = "facebook/sam2.1-hiera-tiny"
# Görüntü uygulamasının okuyacağı PNG dosyasının yolunu belirliyoruz.
INPUT_IMAGE = ROOT / "input.png"
# Video uygulamasının okuyacağı MP4 dosyasının yolunu belirliyoruz.
INPUT_VIDEO = ROOT / "input.mp4"
# Üretilen maske ve videoların kaydedileceği klasörü belirliyoruz.
OUTPUT_DIR = ROOT / "outputs"

# RGB maske rengi ve overlay ağırlığı.
# Maskelenen piksellere uygulanacak rengin RGB bileşenlerini tanımlıyoruz.
MASK_COLOR = (40, 200, 100)
# Maske renginin orijinal piksel üzerindeki ağırlığını yüzde 50 olarak belirliyoruz.
OVERLAY_ALPHA = 0.50
# Mouse ile seçim penceresinin maksimum genişliğini piksel cinsinden belirliyoruz.
DISPLAY_WIDTH = 1000

# CPU için ilk 24 örneklenmiş kareyi işliyoruz.
# Bellek ve CPU yükünü sınırlamak için işlenecek örneklenmiş kare sayısını sınırlıyoruz.
VIDEO_MAX_FRAMES = 24
# Her üç kaynak kareden birini seçerek işlenecek kare sayısını azaltıyoruz.
VIDEO_FRAME_STRIDE = 3
# Video karelerinin yeniden boyutlandırılacağı maksimum genişliği belirliyoruz.
VIDEO_MAX_WIDTH = 640
