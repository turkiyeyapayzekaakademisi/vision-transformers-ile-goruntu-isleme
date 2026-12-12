# Kinetics-400 üzerinde fine-tune edilmiş TimeSformer modelinin adresidir.
MODEL_NAME = "facebook/timesformer-base-finetuned-k400"

# Proje klasöründe bulunması gereken video dosyasıdır.
INPUT_VIDEO = "input.mp4"

# Modelin beklediği kare sayısıdır; checkpoint için 8 olmalıdır.
NUM_FRAMES = 8

# Gösterilecek en yüksek skorlu aktivite sayısıdır.
TOP_K = 5

# Grafiklerin kaydedileceği klasördür.
OUTPUT_DIR = "outputs"
