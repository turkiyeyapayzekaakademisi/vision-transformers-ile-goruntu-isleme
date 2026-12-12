# Dosya yollarını yönetmek için Path sınıfını alıyoruz.
from pathlib import Path
# Inference süresini ölçmek için perf_counter fonksiyonunu alıyoruz.
from time import perf_counter
# Tensor işlemleri ve CPU inference için PyTorch kullanıyoruz.
import torch
# Bicubic interpolation için PyTorch fonksiyonlarını alıyoruz.
import torch.nn.functional as F
# Sayısal derinlik dizilerini işlemek için NumPy kullanıyoruz.
import numpy as np
# Görüntü dosyalarını okumak ve kaydetmek için Pillow kullanıyoruz.
from PIL import Image
# 2D, 3D ve interaktif grafikler için Matplotlib kullanıyoruz.
import matplotlib.pyplot as plt
# Pencere içindeki mouse tuşlarını ayırt etmek için MouseButton alıyoruz.
from matplotlib.backend_bases import MouseButton
# Proje ayarlarını config dosyasından alıyoruz.
from config import (
    MODEL_NAME, IMAGE_SIZE, INPUT_IMAGE, OUTPUT_DIR,
    COLORMAP, SURFACE_MAX_SIZE, INTERACTIVE,
)


# ============================================================
# DEPTH MAP'İN OLUŞTURULMASI VE NORMALİZASYONU
# ============================================================

# Ham model çıktısını orijinal görüntü çözünürlüğüne dönüştüren fonksiyonu tanımlıyoruz.
def resize_depth(predicted_depth, height, width):
    # (B, H, W) tensor'una interpolation için kanal boyutu ekliyoruz.
    depth_4d = predicted_depth.unsqueeze(1)
    # (B, 1, H, W) tensor'unu orijinal görüntü boyutuna büyütüyoruz.
    resized = F.interpolate(depth_4d, size=(height, width), mode="bicubic", align_corners=False)
    # Batch ve kanal boyutlarını kaldırarak iki boyutlu float32 dizi elde ediyoruz.
    depth = resized[0, 0].detach().cpu().numpy().astype(np.float32)
    # Geçersiz model değerlerinin sessizce grafiğe aktarılmasını engelliyoruz.
    if not np.isfinite(depth).all():
        # NaN veya sonsuz değer bulunursa açıklayıcı hata üretiyoruz.
        raise ValueError("Depth map contains NaN or infinite values.")
    # Normalizasyon öncesindeki yeniden boyutlandırılmış model skorlarını döndürüyoruz.
    return depth


# Min-Max normalizasyonunu güvenli biçimde gerçekleştiren fonksiyonu tanımlıyoruz.
def normalize_depth(depth):
    # Derinlik dizisinin minimum değerini hesaplıyoruz.
    minimum = float(depth.min())
    # Derinlik dizisinin maksimum değerini hesaplıyoruz.
    maximum = float(depth.max())
    # Minimum ve maksimum arasındaki farkı hesaplıyoruz.
    value_range = maximum - minimum
    # Sabit bir haritada sıfıra bölme hatasını engelliyoruz.
    if value_range <= 1e-8:
        # Bütün değerler aynıysa sıfırlardan oluşan harita döndürüyoruz.
        return np.zeros_like(depth, dtype=np.float32)
    # Her pikseli görüntüye özgü 0-1 aralığına getiriyoruz.
    normalized = (depth - minimum) / value_range
    # Yuvarlama kaynaklı küçük taşmaları sınırlayarak sonucu döndürüyoruz.
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


# ============================================================
# DEPTH ESTIMATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ
# ============================================================

# Gri, renkli, karşılaştırmalı ve 3D derinlik çıktıları üreten fonksiyonu tanımlıyoruz.
def save_visualizations(image, normalized, output_dir):
    # 0-1 aralığındaki derinlik değerlerini 8 bit gri piksel değerlerine çeviriyoruz.
    grayscale = np.rint(normalized * 255).astype(np.uint8)
    # Gri tonlamalı derinlik haritasını orijinal çözünürlükte kaydediyoruz.
    Image.fromarray(grayscale).save(output_dir / "depth_grayscale.png")
    # Inferno renk paletini kullanarak normalize değerleri RGB renklerine dönüştürüyoruz.
    colored = np.rint(plt.get_cmap(COLORMAP)(normalized)[..., :3] * 255).astype(np.uint8)
    # Renkli haritayı orijinal çözünürlükte kaydediyoruz.
    Image.fromarray(colored).save(output_dir / "depth_colored.png")
    # Üç görseli yan yana göstermek için bir figure oluşturuyoruz.
    figure, axes = plt.subplots(1, 3, figsize=(17, 6), layout="constrained")
    # Karşılaştırma grafiğinin ana başlığını belirliyoruz.
    figure.suptitle("DPT - Monocular Relative Depth Estimation", fontsize=16)
    # Orijinal RGB görüntüyü ilk panelde gösteriyoruz.
    axes[0].imshow(image)
    # İlk panelin başlığını belirliyoruz.
    axes[0].set_title("Original Image")
    # Normalize derinlik haritasını gri tonlamalı olarak gösteriyoruz.
    axes[1].imshow(normalized, cmap="gray", vmin=0, vmax=1)
    # Gri haritanın başlığını belirliyoruz.
    axes[1].set_title("Grayscale Depth")
    # Normalize derinliği inferno renk paleti ile gösteriyoruz.
    heatmap = axes[2].imshow(normalized, cmap=COLORMAP, vmin=0, vmax=1)
    # Renkli haritanın başlığını belirliyoruz.
    axes[2].set_title("Colored Depth")
    # Her panel için gereksiz koordinat eksenlerini gizliyoruz.
    for axis in axes:
        # Görüntü eksenlerini kapatıyoruz.
        axis.axis("off")
    # 0-1 aralığının göreceli ters derinlik anlamını renk skalasında gösteriyoruz.
    figure.colorbar(heatmap, ax=axes[2], shrink=0.65, label="Relative inverse depth (far to near)")
    # Karşılaştırma grafiğini PNG olarak kaydediyoruz.
    figure.savefig(output_dir / "depth_comparison.png", dpi=160)
    # Figure nesnesini kapatarak belleği serbest bırakıyoruz.
    plt.close(figure)

    # Derinlik haritasının orijinal yükseklik ve genişliğini alıyoruz.
    height, width = normalized.shape
    # 3D yüzey için örnekleme adımını hesaplayarak çizim maliyetini azaltıyoruz.
    step = max(1, int(np.ceil(max(height, width) / SURFACE_MAX_SIZE)))
    # Orijinal piksel koordinatlarına karşılık gelen ızgarayı oluşturuyoruz.
    x, y = np.meshgrid(np.arange(0, width, step), np.arange(0, height, step))
    # Derinlik değerlerini aynı adımla örnekliyoruz.
    z = normalized[::step, ::step]
    # Üç boyutlu yüzey grafiği için yeni figure oluşturuyoruz.
    figure = plt.figure(figsize=(12, 8), layout="constrained")
    # 3D koordinat eksenini oluşturuyoruz.
    axis = figure.add_subplot(111, projection="3d")
    # Z ekseni göreceli ters derinlik olan renkli yüzeyi çiziyoruz.
    surface = axis.plot_surface(x, y, z, cmap=COLORMAP, vmin=0, vmax=1, rstride=1, cstride=1, linewidth=0)
    # Görüntünün yatay piksel koordinatını etiketliyoruz.
    axis.set_xlabel("Image X (pixel)")
    # Görüntünün dikey piksel koordinatını etiketliyoruz.
    axis.set_ylabel("Image Y (pixel)")
    # Z ekseninin fiziksel mesafe değil normalize skor olduğunu belirtiyoruz.
    axis.set_zlabel("Relative inverse depth")
    # Z eksenini 0-1 aralığında sabitliyoruz.
    axis.set_zlim(0, 1)
    # Görüntü koordinat sistemine uygun olarak Y yönünü ters çeviriyoruz.
    axis.invert_yaxis()
    # Yüzeyi rahat incelemek için başlangıç bakış açısını ayarlıyoruz.
    axis.view_init(elev=30, azim=-60)
    # Yüzeyin gerçek bir 3D rekonstrüksiyon olmadığını başlıkta belirtiyoruz.
    axis.set_title("DPT - Relative Depth Surface (not metric 3D reconstruction)")
    # Yüzey için renk skalası ekliyoruz.
    figure.colorbar(surface, ax=axis, shrink=0.65, pad=0.12)
    # 3D yüzey görselini kaydediyoruz.
    figure.savefig(output_dir / "depth_3d_surface.png", dpi=160)
    # Figure nesnesini kapatıyoruz.
    plt.close(figure)


# ============================================================
# İNTERAKTİF PİKSEL BAZLI DERİNLİK ANALİZİ
# ============================================================

# Kullanıcının seçtiği piksel değerlerini gösteren interaktif pencereyi tanımlıyoruz.
def interactive_analysis(image, depth, normalized, output_dir):
    # Sol tarafta RGB, sağ tarafta renkli harita için iki panel oluşturuyoruz.
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    # Seçilen noktaların bilgilerini ve grafik işaretlerini tutacak listeleri oluşturuyoruz.
    points, artists = [], []
    # Orijinal görüntüyü sol panelde gösteriyoruz.
    axes[0].imshow(image)
    # Sol panel başlığını belirliyoruz.
    axes[0].set_title("Original Image")
    # Renkli normalize derinlik haritasını sağ panelde gösteriyoruz.
    heatmap = axes[1].imshow(normalized, cmap=COLORMAP, vmin=0, vmax=1)
    # Sağ panel başlığını belirliyoruz.
    axes[1].set_title("Relative Inverse Depth")
    # Her iki görüntünün eksenlerini gizliyoruz.
    for axis in axes:
        # Piksel koordinatları callback içinde korunurken eksenleri gizliyoruz.
        axis.axis("off")
    # Harita için renk skalası ekliyoruz.
    figure.colorbar(heatmap, ax=axes[1], shrink=0.7, label="Far (0) to near (1)")
    # Kullanıcının mouse ve klavye kontrollerini ana başlıkta gösteriyoruz.
    figure.suptitle("Left click: select | R: reset | S: save | Q: quit")

    # Mouse tıklaması gerçekleştiğinde çalışacak fonksiyonu tanımlıyoruz.
    def on_click(event):
        # Yalnızca iki görüntü panelindeki sol tıklamaları işliyoruz.
        if event.button != MouseButton.LEFT or event.inaxes not in axes or event.xdata is None or event.ydata is None:
            # Geçersiz veya panel dışındaki tıklamaları yok sayıyoruz.
            return
        # Tıklanan yatay konumu en yakın piksel koordinatına yuvarlıyoruz.
        x = int(round(event.xdata))
        # Tıklanan dikey konumu en yakın piksel koordinatına yuvarlıyoruz.
        y = int(round(event.ydata))
        # Piksel koordinatlarının derinlik haritası içinde kaldığını kontrol ediyoruz.
        if not (0 <= x < normalized.shape[1] and 0 <= y < normalized.shape[0]):
            # Görüntü dışında kalan koordinatları işlemiyoruz.
            return
        # Ham ve normalize edilmiş skorları aynı pikselden okuyoruz.
        raw, value = float(depth[y, x]), float(normalized[y, x])
        # Noktaya sıralı bir ID atıyoruz.
        point_id = len(points) + 1
        # Seçilen pikselin sayısal bilgilerini listede saklıyoruz.
        points.append((x, y, raw, value))
        # Her iki panelde aynı noktayı işaretliyoruz.
        for axis in axes:
            # Piksel üzerinde beyaz kenarlı mavi bir işaret oluşturuyoruz.
            marker = axis.scatter(x, y, s=65, c="deepskyblue", edgecolors="white", linewidths=1.2)
            # Noktanın ID'sini ve normalize ters derinliğini etiket olarak gösteriyoruz.
            annotation = axis.annotate(f"P{point_id}: {value:.3f}", (x, y), xytext=(0, 10), textcoords="offset points", ha="center", color="white", bbox={"facecolor": "#17344d", "alpha": 0.9, "pad": 3}, annotation_clip=True)
            # Daha sonra sıfırlayabilmek için işaret ve etiketi saklıyoruz.
            artists.extend([marker, annotation])
        # Piksel koordinatlarını ve iki skoru terminalde gösteriyoruz.
        print(f"Point {point_id} | X: {x} | Y: {y} | Raw: {raw:.4f} | Relative Inverse Depth: {value:.4f}")
        # Grafiği yeniden çizerek yeni işaretleri gösteriyoruz.
        figure.canvas.draw_idle()

    # Klavye tuşlarına basıldığında çalışacak fonksiyonu tanımlıyoruz.
    def on_key(event):
        # Tuş değerini küçük harfe dönüştürüyoruz.
        key = (event.key or "").lower()
        # R tuşuyla bütün seçilen noktaları temizliyoruz.
        if key == "r":
            # Eklenen grafik nesnelerini sırayla kaldırıyoruz.
            for artist in artists:
                # İlgili işaret veya etiketi görüntüden siliyoruz.
                artist.remove()
            # Grafik nesneleri listesini temizliyoruz.
            artists.clear()
            # Nokta verilerini temizliyoruz.
            points.clear()
            # Temizlenen grafiği yeniden çiziyoruz.
            figure.canvas.draw_idle()
            # İşlemin tamamlandığını terminale bildiriyoruz.
            print("Points reset.")
        # S tuşuyla mevcut işaretli görseli kaydediyoruz.
        elif key == "s":
            # Seçim bulunmadığında kullanıcıyı bilgilendiriyoruz.
            if not points:
                # Önce bir nokta seçilmesi gerektiğini yazdırıyoruz.
                print("Select at least one point before saving.")
                # Boş analiz görselini kaydetmeden çıkıyoruz.
                return
            # Noktalarla birlikte mevcut figure'ü PNG olarak kaydediyoruz.
            figure.savefig(output_dir / "depth_point_analysis.png", dpi=160)
            # Seçimlerin kaydedildiği dosya yolunu yazdırıyoruz.
            print("Saved:", output_dir / "depth_point_analysis.png")
        # Q tuşuyla interaktif pencereyi kapatıyoruz.
        elif key == "q":
            # Figure'ü kapatarak kullanıcı etkileşimini bitiriyoruz.
            plt.close(figure)

    # Mouse olayını piksel seçim fonksiyonuna bağlıyoruz.
    figure.canvas.mpl_connect("button_press_event", on_click)
    # Klavye olayını tuş kontrol fonksiyonuna bağlıyoruz.
    figure.canvas.mpl_connect("key_press_event", on_key)
    # Kullanıcıya kontrolleri terminal üzerinden de bildiriyoruz.
    print("\n========== INTERACTIVE DEPTH ANALYSIS ==========")
    # Pencerenin yeni kullanıcı girdisini bekleyeceğini açıklıyoruz.
    print("Left click: select | R: reset | S: save | Q: quit")
    # Pencereyi açarak kullanıcı etkileşimini bekliyoruz.
    plt.show()
    # Pencere kapatıldıktan sonra figure kaynaklarını serbest bırakıyoruz.
    plt.close(figure)


# Ana proje akışını tanımlıyoruz.
def main():
    # ========================================================
    # PROJE ALTYAPISI VE PRETRAINED DPT MODELİNİN HAZIRLANMASI
    # ========================================================

    # Hugging Face modelini ve processor'ı yüklemek için ilgili sınıfları alıyoruz.
    from transformers import DPTImageProcessor, DPTForDepthEstimation
    # Çıktı klasörünü yoksa oluşturuyoruz.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Girdi görüntüsünün mevcut olduğunu kontrol ediyoruz.
    if not Path(INPUT_IMAGE).is_file():
        # Eksik görüntü dosyası için açıklayıcı hata üretiyoruz.
        raise FileNotFoundError(f"Input image not found: {INPUT_IMAGE}")
    # Modelin kendi resize ve normalization ayarlarını içeren processor'ı yüklüyoruz.
    processor = DPTImageProcessor.from_pretrained(MODEL_NAME)
    # Pretrained DPT modelini indirip CPU'ya yerleştiriyoruz.
    model = DPTForDepthEstimation.from_pretrained(MODEL_NAME).to("cpu")
    # Modeli inference için evaluation moduna alıyoruz.
    model.eval()
    # Model bilgileri başlığını terminalde gösteriyoruz.
    print("\n========== MODEL ==========")
    # Model adını ve cihazını gösteriyoruz.
    print("Model:", MODEL_NAME, "| Device: CPU")
    # Modeldeki toplam parametre sayısını hesaplayıp gösteriyoruz.
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

    # ========================================================
    # GÖRÜNTÜNÜN MODEL İÇİN HAZIRLANMASI
    # ========================================================

    # Görüntüyü üç kanallı RGB formatına dönüştürüyoruz.
    image = Image.open(INPUT_IMAGE).convert("RGB")
    # Orijinal görüntünün genişliğini ve yüksekliğini alıyoruz.
    width, height = image.size
    # Modelin istediği sabit boyuta resize ve checkpoint normalizasyonu uyguluyoruz.
    inputs = processor(images=image, size={"height": IMAGE_SIZE, "width": IMAGE_SIZE}, keep_aspect_ratio=False, return_tensors="pt")
    # Girdi bilgileri başlığını yazdırıyoruz.
    print("\n========== MODEL INPUT ==========")
    # Orijinal görüntünün W x H boyutunu gösteriyoruz.
    print("Original Image Size:", (width, height))
    # Model tensor'unun B x C x H x W boyutunu gösteriyoruz.
    print("Pixel Values Shape:", tuple(inputs["pixel_values"].shape))

    # ========================================================
    # DPT İLE MONOCULAR DEPTH ESTIMATION
    # ========================================================

    # Model inference süresini ölçmek için başlangıç zamanını alıyoruz.
    start = perf_counter()
    # Gradient hesaplamalarını kapatarak bellek kullanımını azaltıyoruz.
    with torch.inference_mode():
        # Tek RGB görüntüden göreceli ters derinlik tahmini elde ediyoruz.
        outputs = model(**inputs)
    # Model inference süresini saniye cinsinden hesaplıyoruz.
    elapsed = perf_counter() - start
    # Modelin ham derinlik tensor'unu alıyoruz.
    predicted_depth = outputs.predicted_depth
    # Ham çıktı başlığını terminalde gösteriyoruz.
    print("\n========== RAW MODEL OUTPUT ==========")
    # B x H x W biçimindeki ham derinlik tensor boyutunu yazdırıyoruz.
    print("Predicted Depth Shape:", tuple(predicted_depth.shape))
    # Sadece model forward işleminin süresini gösteriyoruz.
    print(f"Inference Time: {elapsed:.3f} s")

    # ========================================================
    # DEPTH MAP'İN OLUŞTURULMASI VE NORMALİZASYONU
    # ========================================================

    # Tahmini orijinal görüntü çözünürlüğüne bicubic interpolation ile getiriyoruz.
    depth = resize_depth(predicted_depth, height, width)
    # Görselleştirme için ters derinlik skorlarını 0-1 aralığına getiriyoruz.
    normalized = normalize_depth(depth)
    # Normalizasyon öncesindeki float32 ters derinlik dizisini kaydediyoruz.
    np.save(OUTPUT_DIR / "depth_map.npy", depth)
    # Derinlik haritasının boyutlarını ve değer aralıklarını gösteriyoruz.
    print("\n========== DEPTH MAP ==========")
    # Orijinal çözünürlükteki derinlik haritası boyutunu yazdırıyoruz.
    print("Resized Depth Shape:", depth.shape)
    # Ham yeniden boyutlandırılmış skorların minimum ve maksimumunu yazdırıyoruz.
    print(f"Raw Min / Max: {depth.min():.4f} / {depth.max():.4f}")
    # Normalize edilmiş skorların minimum ve maksimumunu yazdırıyoruz.
    print(f"Normalized Min / Max: {normalized.min():.4f} / {normalized.max():.4f}")
    # Skorların fiziksel mesafe olmadığını hatırlatıyoruz.
    print("Relative inverse depth only; values are not meters.")

    # ========================================================
    # DEPTH ESTIMATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ
    # ========================================================

    # Statik derinlik görsellerini oluşturup kaydediyoruz.
    save_visualizations(image, normalized, OUTPUT_DIR)
    # Statik çıktıların hazır olduğunu terminalde bildiriyoruz.
    print("\nStatic outputs saved:", OUTPUT_DIR)

    # ========================================================
    # İNTERAKTİF PİKSEL BAZLI DERİNLİK ANALİZİ
    # ========================================================

    # İnteraktif analiz ayarının etkin olup olmadığını kontrol ediyoruz.
    if INTERACTIVE:
        # Modeli yeniden çalıştırmadan hazır harita üzerinden piksel analizi yapıyoruz.
        interactive_analysis(image, depth, normalized, OUTPUT_DIR)
    # Projenin tamamlandığını terminalde bildiriyoruz.
    print("\n========== PROJECT COMPLETED ==========")


# Dosya doğrudan çalıştırıldığında ana fonksiyonu başlatıyoruz.
if __name__ == "__main__":
    # Projenin ana akışını çalıştırıyoruz.
    main()
