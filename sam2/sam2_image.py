# İnteraktif görüntü penceresi ve mouse işlemleri için OpenCV'yi içe aktarıyoruz.
import cv2
# Görüntü dizileri, maskeler ve en iyi skor seçimi için NumPy'ı içe aktarıyoruz.
import numpy as np
# Tensor işlemleri ve model inference için PyTorch'u içe aktarıyoruz.
import torch
# Görüntüyü RGB olarak okumak ve PNG çıktıları kaydetmek için Pillow Image sınıfını alıyoruz.
from PIL import Image
# Alternatif maske grafiği oluşturmak için Matplotlib'i içe aktarıyoruz.
import matplotlib
# OpenCV arayüzüyle çakışmaması için Matplotlib'in penceresiz Agg backend'ini seçiyoruz.
matplotlib.use('Agg')
# Grafik oluşturma ve dosyaya kaydetme fonksiyonlarını içe aktarıyoruz.
import matplotlib.pyplot as plt
# Hugging Face üzerinden SAM 2 görüntü modeli ve processor sınıflarını alıyoruz.
from transformers import Sam2Model, Sam2Processor
# Model adını, girdi görüntüsünü ve çıktı klasörünü config dosyasından alıyoruz.
from config import MODEL_NAME, INPUT_IMAGE, OUTPUT_DIR
# Ortak mouse seçim arayüzünü ve maske renklendirme fonksiyonunu içe aktarıyoruz.
from utils import PromptSelector, overlay


# Görüntü segmentation uygulamasının ana fonksiyonunu tanımlıyoruz.
def main():
    # PROJE ALTYAPISI VE PRETRAINED SAM 2 MODELİNİN HAZIRLANMASI
    # Girdi görüntüsünün belirtilen konumda bir dosya olarak bulunup bulunmadığını kontrol ediyoruz.
    if not INPUT_IMAGE.is_file():
        # Görüntü yoksa dosya yolunu içeren hata oluşturarak uygulamayı durduruyoruz.
        raise FileNotFoundError(INPUT_IMAGE)
    # Çıktı klasörü yoksa oluşturuyor, varsa hata vermeden devam ediyoruz.
    OUTPUT_DIR.mkdir(exist_ok=True)
    # Checkpoint'e ait görüntü ve prompt ön işleme ayarlarını yüklüyoruz.
    processor = Sam2Processor.from_pretrained(MODEL_NAME)
    # Pretrained model ağırlıklarını yükleyip CPU'ya taşıyor ve evaluation moduna geçiriyoruz.
    model = Sam2Model.from_pretrained(MODEL_NAME).to('cpu').eval()
    # Kullanılan checkpoint ve cihaz bilgisini terminalde gösteriyoruz.
    print('Model:', MODEL_NAME, '| Device: CPU')

    # GÖRÜNTÜNÜN HAZIRLANMASI VE IMAGE EMBEDDING OLUŞTURULMASI
    # Görüntüyü RGB formatına dönüştürüp NumPy dizisi olarak belleğe alıyoruz.
    image = np.array(Image.open(INPUT_IMAGE).convert('RGB'))
    # Görüntüyü processor ile yeniden boyutlandırıp normalize ederek PyTorch tensor'larına dönüştürüyoruz.
    inputs = processor(images=Image.fromarray(image), return_tensors='pt')
    # Maskeleri daha sonra orijinal çözünürlüğe getirmek için orijinal görüntü boyutlarını saklıyoruz.
    original_sizes = inputs['original_sizes']
    # İlk gerçek prompt sırasında image encoder çalışır; sonra çıktı embedding'i saklanır.
    # Henüz image encoder çalışmadığı için embedding önbelleğini boş başlatıyoruz.
    image_embeddings = None
    # Modelin görüntü girdisinin [batch, kanal, yükseklik, genişlik] boyutlarını yazdırıyoruz.
    print('Pixel Values Shape:', tuple(inputs['pixel_values'].shape))

    # İNTERAKTİF POINT VE BOUNDING BOX PROMPT'LARININ OLUŞTURULMASI
    # Görüntü üzerinde mouse ile prompt seçilebilecek OpenCV arayüzünü oluşturuyoruz.
    ui = PromptSelector(image, 'SAM 2 - Image')
    # Alternatif maskeler ve tahmini IoU skorları için başlangıç değerlerini boş bırakıyoruz.
    masks = scores = None
    # Henüz en iyi maskenin indeksi belirlenmediği için None atıyoruz.
    best = None
    # Kullanıcının kullanabileceği mouse ve klavye komutlarını terminalde açıklıyoruz.
    print('Left: positive | Right: negative | B: box mode | Enter: predict | R: reset | S: save | Q: quit')
    # Hata veya çıkış durumunda pencereyi kapatabilmek için try-finally yapısını başlatıyoruz.
    try:
        # Kullanıcı çıkış komutu verene kadar interaktif uygulamayı açık tutuyoruz.
        while True:
            # Görüntüyü güncelleyip kullanıcının klavye tuş kodunu alıyoruz.
            key = ui.key()
            # Q veya Esc tuşuna basılıp basılmadığını kontrol ediyoruz.
            if key in (ord('q'), 27):
                # Çıkış komutu verildiğinde döngüyü sonlandırıyoruz.
                break
            # Enter tuşunun farklı sistemlerde dönebilen 10 ve 13 kodlarını kontrol ediyoruz.
            if key in (10, 13):
                # Geçerli pozitif nokta veya kutu prompt'u yoksa inference yapmıyoruz.
                if not ui.valid():
                    # Kullanıcıya önce pozitif nokta ya da kutu seçmesi gerektiğini bildiriyoruz.
                    print('Add a positive point or a box first.')
                    # Döngünün başına dönüp yeni kullanıcı girdisini bekliyoruz.
                    continue
                # SAM 2 İLE PROMPT TABANLI IMAGE SEGMENTATION
                # Prompt koordinatlarını orijinal boyut bilgisine göre processor ile model girdisine dönüştürüyoruz.
                prompt_inputs = processor(original_sizes=original_sizes,
                                          # Arayüzden gelen nokta, etiket ve kutu parametrelerini açıp PyTorch tensor formatı istiyoruz.
                                          **ui.prompt(), return_tensors='pt')
                # Processor çıktısındaki anahtar ve değerlerden model girdileri için yeni sözlük oluşturuyoruz.
                model_inputs = {k: v for k,v in prompt_inputs.items()
                                # Sadece modelin kabul ettiği nokta, nokta etiketi ve bounding box tensor'larını tutuyoruz.
                                if k in ('input_points','input_labels','input_boxes')}
                # Görüntünün embedding'leri daha önce hesaplanmış mı kontrol ediyoruz.
                if image_embeddings is None:
                    # İlk tahminde image encoder'ın çalışması için görüntü tensor'unu model girdisine ekliyoruz.
                    model_inputs['pixel_values'] = inputs['pixel_values']
                    # Görüntü embedding'lerinin ilk kez hesaplanacağını terminalde belirtiyoruz.
                    print('Image Encoder: computing embeddings')
                # Embedding önbelleği doluysa image encoder'ın tekrar çalışmasını önlüyoruz.
                else:
                    # Önceden hesaplanmış görüntü embedding'lerini model girdisi olarak kullanıyoruz.
                    model_inputs['image_embeddings'] = image_embeddings
                    # Embedding'lerin önbellekten tekrar kullanıldığını terminalde gösteriyoruz.
                    print('Image Encoder: reusing embeddings')
                # Gradient hesaplamalarını kapatarak inference sırasında bellek kullanımını azaltıyoruz.
                with torch.inference_mode():
                    # Prompt ile birden fazla maske adayı ve bunların tahmini kalite skorlarını üretiyoruz.
                    outputs = model(**model_inputs, multimask_output=True)
                # Image encoder çıktısını sonraki prompt'larda tekrar kullanmak üzere saklıyoruz.
                image_embeddings = outputs.image_embeddings
                # Saklanan görsel embedding tensor'larının boyutlarını terminalde gösteriyoruz.
                print('Image Embeddings:', [tuple(x.shape) for x in image_embeddings])
                # Ham maske skor tensor'unun boyutlarını terminalde gösteriyoruz.
                print('Pred Masks:', tuple(outputs.pred_masks.shape))
                # Tahmini IoU skor tensor'unun boyutlarını terminalde gösteriyoruz.
                print('IoU Scores:', tuple(outputs.iou_scores.shape))
                # Maskeleri orijinal boyuta getirip en yüksek skorlu olanı seçiyoruz.
                # Ham maskeleri orijinal görüntü boyutuna getirip ilk görüntü ve hedefe ait maskeleri boolean NumPy dizisine çeviriyoruz.
                masks = processor.post_process_masks(outputs.pred_masks.cpu(), original_sizes)[0][0].numpy().astype(bool)
                # İlk görüntü ve ilk hedefin alternatif maske kalite skorlarını NumPy dizisi olarak alıyoruz.
                scores = outputs.iou_scores[0,0].cpu().numpy()
                # En yüksek tahmini IoU skoruna sahip maske adayının indeksini buluyoruz.
                best = int(np.argmax(scores))
                # Tüm tahmini skorları ve seçilen maskenin kullanıcıya gösterilecek sıra numarasını yazdırıyoruz.
                print('Predicted IoU:', scores, '| Best mask:', best + 1)
                # En iyi maskeyi orijinal görüntü üzerinde renklendirip arayüzün sonucu olarak saklıyoruz.
                ui.result = overlay(image, masks[best])

            # SEGMENTATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ VE KAYDEDİLMESİ
            # S tuşuna basıldığında son segmentation sonuçlarını dosyaya kaydetmeye başlıyoruz.
            if key == ord('s'):
                # Geçerli bir tahmin ve seçilmiş maske indeksi olup olmadığını kontrol ediyoruz.
                if ui.result is None or best is None:
                    # Henüz tahmin yapılmadıysa veya prompt değiştiyse kullanıcıyı uyarıyoruz.
                    print('Run segmentation before saving.')
                    # Dosya kaydetmeden kullanıcı girdisi döngüsüne geri dönüyoruz.
                    continue
                # Boolean maskeyi 0 (siyah) ve 255 (beyaz) piksel değerlerine çevirip PNG olarak kaydediyoruz.
                Image.fromarray(masks[best].astype(np.uint8)*255).save(OUTPUT_DIR/'segmentation_mask.png')
                # En iyi maskenin RGB overlay görüntüsünü PNG olarak kaydediyoruz.
                Image.fromarray(ui.result).save(OUTPUT_DIR/'segmentation_overlay.png')
                # Her maske adayına ayrı bir alt grafik düşecek şekilde yatay Matplotlib figure oluşturuyoruz.
                fig, axes = plt.subplots(1,len(masks), figsize=(5*len(masks),5), squeeze=False)
                # Grafik eksenlerini ve bunlara karşılık gelen maske indekslerini sırayla dolaşıyoruz.
                for i, ax in enumerate(axes[0]):
                    # Her adayın renkli overlay sonucunu kendi alt grafiğinde gösteriyoruz.
                    ax.imshow(overlay(image,masks[i]))
                    # Maske numarasını, tahmini IoU skorunu ve en iyi maske işaretini başlığa ekliyoruz.
                    ax.set_title(f'Mask {i+1} | IoU: {scores[i]:.3f}' + (' | Best' if i==best else ''))
                    # Görüntü üzerindeki gereksiz koordinat eksenlerini gizliyoruz.
                    ax.axis('off')
                # Alt grafiklerin başlıkları ve görüntülerinin birbirine taşmaması için yerleşimi düzenliyoruz.
                fig.tight_layout()
                # Alternatif maskelerin karşılaştırmasını 150 DPI çözünürlükte PNG olarak kaydediyoruz.
                fig.savefig(OUTPUT_DIR/'mask_candidates.png', dpi=150)
                # Kaydetme bittikten sonra Matplotlib figure'ını kapatıp kaynakları serbest bırakıyoruz.
                plt.close(fig)
                # Çıktıların kaydedildiği klasör yolunu terminalde gösteriyoruz.
                print('Saved:', OUTPUT_DIR)
    # Normal çıkış veya hata durumunda da çalışacak temizlik bölümünü tanımlıyoruz.
    finally:
        # Açık OpenCV pencerelerinin tamamını kapatıyoruz.
        cv2.destroyAllWindows()


# Dosyanın başka bir modülden içe aktarılmak yerine doğrudan çalıştırıldığını kontrol ediyoruz.
if __name__ == '__main__':
    # Görüntü uygulamasının ana fonksiyonunu çağırıyoruz.
    main()
