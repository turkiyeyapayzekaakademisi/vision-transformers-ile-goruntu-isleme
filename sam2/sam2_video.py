# Video okuma, kare boyutlandırma, interaktif pencere ve video yazma için OpenCV'yi alıyoruz.
import cv2
# Model inference ve tensor veri tipleri için PyTorch'u içe aktarıyoruz.
import torch
# SAM 2 video modeli ve video processor sınıflarını içe aktarıyoruz.
from transformers import Sam2VideoModel, Sam2VideoProcessor
# Model, dosya yolları ve CPU kullanımını sınırlayan video ayarlarını config dosyasından alıyoruz.
from config import MODEL_NAME, INPUT_VIDEO, OUTPUT_DIR, VIDEO_MAX_FRAMES, VIDEO_FRAME_STRIDE, VIDEO_MAX_WIDTH
# İlk karede mouse ile hedef seçme ve renkli maske oluşturma işlevlerini içe aktarıyoruz.
from utils import PromptSelector, overlay


# Video object segmentation uygulamasının ana fonksiyonunu tanımlıyoruz.
def main():
    # VİDEONUN HAZIRLANMASI VE İLK KAREDE NESNE SEÇİMİ
    # Girdi video dosyasının proje klasöründe bulunup bulunmadığını kontrol ediyoruz.
    if not INPUT_VIDEO.is_file():
        # Video eksikse kullanıcıya dosyayı hangi konuma koyacağını belirten hata veriyoruz.
        raise FileNotFoundError(f'Place a short video at: {INPUT_VIDEO}')
    # Çıktı klasörü bulunmuyorsa oluşturuyoruz.
    OUTPUT_DIR.mkdir(exist_ok=True)
    # Video dosyasını kare kare okuyacak OpenCV VideoCapture nesnesini oluşturuyoruz.
    capture = cv2.VideoCapture(str(INPUT_VIDEO))
    # Video dosyasının başarıyla açılıp açılmadığını kontrol ediyoruz.
    if not capture.isOpened():
        # Video açılamazsa açıklamalı bir hata ile işlemi durduruyoruz.
        raise RuntimeError('Video could not be opened.')
    # Kaynak videonun saniyedeki kare sayısını (FPS) okuyoruz.
    fps = capture.get(cv2.CAP_PROP_FPS)
    # FPS değerinin pozitif ve kullanılabilir olduğunu kontrol ediyoruz.
    if not fps > 0:
        # Geçersiz FPS durumunda video okuma kaynağını kapatıyoruz.
        capture.release()
        # Çıktı FPS'i hesaplanamayacağı için hata veriyoruz.
        raise RuntimeError('Invalid source FPS.')
    # İşlenecek karelerin listesini ve kaynak kare indeksini başlangıçta boş ve sıfır yapıyoruz.
    frames, index = [], 0
    # Video okuma sırasında hata olsa bile kaynağı kapatabilmek için try-finally başlatıyoruz.
    try:
        # Yapılandırılan maksimum örneklenmiş kare sayısına ulaşana kadar videoyu okuyoruz.
        while len(frames) < VIDEO_MAX_FRAMES:
            # Bir sonraki kareyi ve okumanın başarılı olup olmadığını alıyoruz.
            ok, frame = capture.read()
            # Video sonuna gelindiyse veya kare okunamadıysa kontrol ediyoruz.
            if not ok:
                # Daha fazla kare okunamadığında döngüyü sonlandırıyoruz.
                break
            # Kare indeksinin stride değerine tam bölünüp bölünmediğine bakarak örnekleme yapıyoruz.
            if index % VIDEO_FRAME_STRIDE == 0:
                # Seçilen karenin orijinal yükseklik ve genişliğini alıyoruz.
                h,w = frame.shape[:2]
                # Genişliği üst sınıra göre azaltıp video codec'i için en az iki ve çift sayı yapıyoruz.
                width = max(2, min(w, VIDEO_MAX_WIDTH)//2*2)
                # En-boy oranını koruyarak yüksekliği hesaplıyor ve çift sayı olacak şekilde ayarlıyoruz.
                height = max(2, round(h*width/w)//2*2)
                # Kareyi hesaplanan genişlik ve yükseklik değerlerine yeniden boyutlandırıyoruz.
                frame = cv2.resize(frame,(width,height))
                # OpenCV'nin BGR karesini RGB'ye dönüştürüp işlenecek kareler listesine ekliyoruz.
                frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            # Örneklenmese bile her okunan kaynak kare için indeksi bir artırıyoruz.
            index += 1
    # Video okuma döngüsü tamamlandığında veya hata oluştuğunda temizlik yapıyoruz.
    finally:
        # VideoCapture nesnesini kapatıp dosya ve bellek kaynaklarını serbest bırakıyoruz.
        capture.release()
    # İşlenebilecek en az bir karenin okunup okunmadığını kontrol ediyoruz.
    if not frames:
        # Liste boşsa modelin kullanabileceği kare bulunmadığı için hata veriyoruz.
        raise RuntimeError('No frames decoded.')
    # Seçilen kare sayısını ve örnekleme oranına göre ayarlanan çıktı FPS'ini yazdırıyoruz.
    print('Selected frames:',len(frames),'| Output FPS:',fps/VIDEO_FRAME_STRIDE)
    # İlk video karesinde kullanıcıya hedef nesne seçtirecek arayüzü oluşturuyoruz.
    ui = PromptSelector(frames[0], 'SAM 2 - Select object on first frame')
    # Mouse ve klavye ile hedef seçimi komutlarını terminalde gösteriyoruz.
    print('Left/right: point | B: box | Enter: track | R: reset | Q: quit')
    # Seçim arayüzünden çıkarken pencereleri kapatabilmek için try-finally başlatıyoruz.
    try:
        # Kullanıcı geçerli prompt verene veya çıkana kadar seçim penceresini açık tutuyoruz.
        while True:
            # Arayüzü güncelliyor ve klavye tuş kodunu alıyoruz.
            key = ui.key()
            # Q veya Esc ile çıkış istenip istenmediğini kontrol ediyoruz.
            if key in (ord('q'),27):
                # Çıkış seçilmişse model yüklemeden ana fonksiyonu sonlandırıyoruz.
                return
            # Enter'a basılmış ve geçerli bir pozitif nokta veya kutu seçilmiş mi kontrol ediyoruz.
            if key in (10,13) and ui.valid():
                # Seçilen koordinat ve etiketleri processor'a aktarılacak prompt sözlüğüne dönüştürüyoruz.
                prompt = ui.prompt()
                # Geçerli hedef seçildiğinde seçim döngüsünü sonlandırıyoruz.
                break
    # Seçim tamamlandığında veya hata olduğunda pencere temizliği gerçekleştiriyoruz.
    finally:
        # Açık OpenCV pencerelerinin tamamını kapatıyoruz.
        cv2.destroyAllWindows()

    # PRETRAINED SAM 2 VİDEO MODELİNİN VE MEMORY SESSION'IN HAZIRLANMASI
    # Checkpoint'e ait video ve prompt ön işleme sınıfını yüklüyoruz.
    processor = Sam2VideoProcessor.from_pretrained(MODEL_NAME)
    # Pretrained SAM 2 video modelini CPU üzerinde yükleyip evaluation moduna alıyoruz.
    model = Sam2VideoModel.from_pretrained(MODEL_NAME).to('cpu').eval()
    # Kareler, CPU cihazı ve float32 veri tipiyle video inference session'ı başlatıyoruz.
    session = processor.init_video_session(video=frames,inference_device='cpu',dtype=torch.float32)
    # İlk kareye (frame_idx=0) ID'si 1 olan tek hedef nesnenin prompt'unu ekliyoruz.
    processor.add_inputs_to_inference_session(inference_session=session,frame_idx=0,obj_ids=1,**prompt)
    # Örneklenen karelerin çıktı video yüksekliğini ve genişliğini alıyoruz.
    h,w = frames[0].shape[:2]
    # Maskeli videonun kaydedileceği MP4 dosyasının yolunu oluşturuyoruz.
    path = OUTPUT_DIR/'video_segmentation.mp4'
    # MP4V codec'i, örneklemeye göre azaltılmış FPS ve kare boyutuyla VideoWriter oluşturuyoruz.
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps/VIDEO_FRAME_STRIDE,(w,h))
    # VideoWriter nesnesinin başarıyla açıldığını kontrol ediyoruz.
    if not writer.isOpened():
        # Yazıcı açılamazsa ilişkili kaynakları serbest bırakıyoruz.
        writer.release()
        # Video çıktısı oluşturulamadığı için açıklamalı hata veriyoruz.
        raise RuntimeError('Video writer could not be opened.')
    # SAM 2 İLE VIDEO OBJECT SEGMENTATION VE MASKE PROPAGATION
    # Çıktıya yazılan kareleri saymak için sayacı sıfırdan başlatıyoruz.
    count = 0
    # Video işleme sırasında hata oluşsa bile yazıcıyı kapatabilmek için try-finally başlatıyoruz.
    try:
        # Gradient hesaplamalarını devre dışı bırakarak video inference maliyetini azaltıyoruz.
        with torch.inference_mode():
            # İlk karede prompt'u işler, diğer karelerde hafıza üzerinden maskeyi yayar.
            # İlk kareyi kullanıcı prompt'uyla işleyerek hedef nesnenin başlangıç maske tahminini oluşturuyoruz.
            model(inference_session=session,frame_idx=0)
            # Video modelinin hafıza mekanizmasıyla maskeyi karelere yayan iterator çıktılarında dolaşıyoruz.
            for output in model.propagate_in_video_iterator(session):
                # Modelin döndürdüğü maskenin ait olduğu örneklenmiş kare indeksini alıyoruz.
                i = output.frame_idx
                # Ham maske skorlarını kare çözünürlüğüne getirip binary maskeye dönüştürüyoruz.
                masks = processor.post_process_masks([output.pred_masks],original_sizes=[[h,w]],binarize=True)[0]
                # İlk hedefe ait ilk maskeyi CPU üzerinde boolean NumPy dizisi olarak alıyoruz.
                mask = masks[0,0].cpu().numpy().astype(bool)
                # VİDEO SEGMENTATION SONUÇLARININ GÖRSELLEŞTİRİLMESİ VE KAYDEDİLMESİ
                # Maskeyi ilgili RGB kareye renkli overlay olarak uygulayıp video yazımı için BGR'ye çeviriyoruz.
                result = cv2.cvtColor(overlay(frames[i],mask),cv2.COLOR_RGB2BGR)
                # Maskelenen kareyi çıktı video dosyasına yazıyoruz.
                writer.write(result)
                # Başarıyla yazılan kare sayısını bir artırıyoruz.
                count += 1
                # İşlenen karenin sıra numarasını, toplam kare sayısını ve maskelenen piksel sayısını yazdırıyoruz.
                print(f'Frame {i+1}/{len(frames)} | Mask Pixels: {mask.sum()}')
    # İşlem tamamlandığında veya hata oluştuğunda yazıcıyı kapatma bölümüne geçiyoruz.
    finally:
        # VideoWriter'ı kapatarak MP4 dosyasının yazımını tamamlıyor ve kaynakları serbest bırakıyoruz.
        writer.release()
    # Çıktı video yolunu ve yazılan toplam kare sayısını terminalde gösteriyoruz.
    print('Saved:',path,'| Frames:',count)


# Dosyanın doğrudan çalıştırılıp çalıştırılmadığını kontrol ediyoruz.
if __name__ == '__main__':
    # Video segmentation ana fonksiyonunu başlatıyoruz.
    main()
