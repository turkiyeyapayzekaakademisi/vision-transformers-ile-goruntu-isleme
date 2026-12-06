# Bu modülün görüntü ve video tarafından ortak kullanılan işlevlerini tanımlıyoruz.
"""Görüntü ve video uygulamalarında ortak kullanılan yardımcı işlemler."""
# Mouse olayları, pencere ve görüntü çizimleri için OpenCV'yi içe aktarıyoruz.
import cv2
# Görüntü dizileri ve piksel hesaplamaları için NumPy'ı içe aktarıyoruz.
import numpy as np
# Maske rengi, karıştırma ağırlığı ve pencere genişliğini config dosyasından alıyoruz.
from config import MASK_COLOR, OVERLAY_ALPHA, DISPLAY_WIDTH


# RGB görüntü ve boolean maske alıp renkli overlay döndüren fonksiyonu tanımlıyoruz.
def overlay(image, mask):
    # Yalnızca maskeye ait pikselleri renklendiriyoruz (RGB).
    # Orijinal görüntüyü değiştirmemek için piksel dizisinin kopyasını oluşturuyoruz.
    result = image.copy()
    # Maskenin True olduğu piksellerde orijinal rengin ağırlıklı katkısını hesaplıyoruz.
    result[mask] = np.round((1 - OVERLAY_ALPHA) * image[mask] +
                            # Maske renginin katkısını ekleyip sonucu 0–255 aralığındaki uint8 piksel tipine dönüştürüyoruz.
                            OVERLAY_ALPHA * np.array(MASK_COLOR)).astype(np.uint8)
    # Renkli maskenin uygulandığı yeni RGB görüntüyü döndürüyoruz.
    return result


# Görüntü üzerinde nokta ve kutu seçimini yöneten sınıfı tanımlıyoruz.
class PromptSelector:
    # Mouse koordinatlarını orijinal görüntü koordinatlarına dönüştürüyoruz.
    # Görüntü ve pencere adıyla seçim arayüzünün başlangıç durumunu hazırlıyoruz.
    def __init__(self, image, window):
        # Orijinal RGB görüntüyü nesnenin içinde saklıyoruz.
        self.image = image
        # OpenCV pencere adını saklıyoruz.
        self.window = window
        # Görüntünün ilk iki boyutundan yükseklik ve genişliği alıyoruz.
        h, w = image.shape[:2]
        # Pencere genişliğini görüntü genişliği ile ayarlanan üst sınırın küçüğü olarak seçiyoruz.
        self.dw = min(w, DISPLAY_WIDTH)
        # En-boy oranını koruyarak pencere yüksekliğini hesaplıyor, en az bir piksel olmasını sağlıyoruz.
        self.dh = max(1, round(h * self.dw / w))
        # Seçilen koordinatlar ve bunların pozitif/negatif etiketleri için boş listeler oluşturuyoruz.
        self.points, self.labels = [], []
        # Henüz tamamlanmış kutu veya sürükleme başlangıç/bitiş noktası olmadığını belirtiyoruz.
        self.box = self.start = self.end = None
        # Başlangıçta kutu modu yerine nokta modunu etkin tutuyoruz.
        self.box_mode = False
        # Henüz görüntülenecek segmentation sonucu olmadığını belirtiyoruz.
        self.result = None
        # OpenCV penceresini görüntü boyutuna göre otomatik ayarlanacak biçimde oluşturuyoruz.
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        # Penceredeki mouse olaylarını self.mouse fonksiyonuna yönlendiriyoruz.
        cv2.setMouseCallback(window, self.mouse)

    # Pencere koordinatlarını orijinal görüntü koordinatlarına çeviren fonksiyonu tanımlıyoruz.
    def coords(self, x, y):
        # Orijinal görüntünün yüksekliğini ve genişliğini alıyoruz.
        h, w = self.image.shape[:2]
        # X koordinatını genişlik oranıyla ölçekleyip görüntü sınırları içinde tutuyoruz.
        return [min(w-1, max(0, round(x*w/self.dw))),
                # Y koordinatını yükseklik oranıyla ölçekleyip görüntü sınırları içinde tutuyoruz.
                min(h-1, max(0, round(y*h/self.dh)))]

    # OpenCV'nin mouse olay türü, koordinat ve ek olay bilgileriyle çağırdığı fonksiyonu tanımlıyoruz.
    def mouse(self, event, x, y, flags, param):
        # Tıklanan veya sürüklenen konumu orijinal görüntü koordinatlarına dönüştürüyoruz.
        p = self.coords(x, y)
        # Kutu çizme modu aktifse mouse olaylarını dikdörtgen oluşturmak için kullanıyoruz.
        if self.box_mode:
            # Sol mouse tuşuna basıldığında sürüklemeyi başlatıyoruz.
            if event == cv2.EVENT_LBUTTONDOWN:
                # Kutunun başlangıç ve geçici bitiş noktalarını aynı koordinata ayarlıyoruz.
                self.start = self.end = p
            # Mouse hareket ediyorsa ve bir sürükleme başladıysa kutunun boyutunu güncelliyoruz.
            elif event == cv2.EVENT_MOUSEMOVE and self.start is not None:
                # Geçici bitiş noktasını mouse'un son konumuna ayarlıyoruz.
                self.end = p
            # Sol tuş bırakıldığında sürükleme işlemini tamamlıyoruz.
            elif event == cv2.EVENT_LBUTTONUP and self.start is not None:
                # Başlangıç ve son koordinatları iki ayrı değişkene alıyoruz.
                a, b = self.start, p
                # Sürükleme yönünden bağımsız olarak sol üst köşenin x ve y değerlerini buluyoruz.
                box = [min(a[0], b[0]), min(a[1], b[1]),
                       # Sağ alt köşenin x ve y değerlerini bularak [x_min, y_min, x_max, y_max] kutusunu tamamlıyoruz.
                       max(a[0], b[0]), max(a[1], b[1])]
                # Kutunun pozitif genişlik ve yüksekliğe sahip olduğunu kontrol ediyoruz.
                if box[2] > box[0] and box[3] > box[1]:
                    # Geçerli kutuyu model prompt'u olarak saklıyoruz.
                    self.box = box
                    # Prompt değiştiği için eski maske sonucunu geçersiz kılıyoruz.
                    self.result = None
                # Geçici sürükleme koordinatlarını temizliyoruz.
                self.start = self.end = None
                # Kutu seçimi tamamlanınca nokta moduna geri dönüyoruz.
                self.box_mode = False
        # Nokta modunda sol veya sağ tuşa basılıp basılmadığını kontrol ediyoruz.
        elif event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            # Seçilen orijinal görüntü koordinatını nokta listesine ekliyoruz.
            self.points.append(p)
            # Sol tuş için 1 (pozitif), sağ tuş için 0 (negatif) etiketi ekliyoruz.
            self.labels.append(int(event == cv2.EVENT_LBUTTONDOWN))
            # Yeni nokta eklendiği için eski segmentation sonucunu geçersiz kılıyoruz.
            self.result = None

    # Mevcut prompt'ları ve görüntülenen sonucu temizleyen fonksiyonu tanımlıyoruz.
    def reset(self):
        # Seçilmiş tüm noktaları siliyoruz.
        self.points.clear()
        # Noktalara ait pozitif ve negatif etiketleri siliyoruz.
        self.labels.clear()
        # Kutu, geçici sürükleme ve maske sonucu bilgilerini temizliyoruz.
        self.box = self.start = self.end = self.result = None
        # Arayüzü tekrar nokta moduna getiriyoruz.
        self.box_mode = False

    # Tahmin yapılabilmesi için yeterli prompt olup olmadığını kontrol eden fonksiyonu tanımlıyoruz.
    def valid(self):
        # En az bir pozitif nokta veya geçerli kutu varsa True döndürüyoruz.
        return self.box is not None or 1 in self.labels

    # Seçimleri SAM 2 processor'ına verilecek parametrelere dönüştüren fonksiyonu tanımlıyoruz.
    def prompt(self):
        # Bütün noktalar aynı hedef nesne için bir prompt grubudur.
        # Prompt parametrelerini tutacak boş sözlük oluşturuyoruz.
        args = {}
        # Kullanıcı en az bir nokta seçtiyse nokta parametrelerini ekliyoruz.
        if self.points:
            # Noktaları ve etiketleri tek batch ve tek hedef nesne olacak biçimde iç içe listelere alıyoruz.
            args.update(input_points=[[self.points]], input_labels=[[self.labels]])
        # Kullanıcı bir kutu seçtiyse kutu parametresini ekliyoruz.
        if self.box is not None:
            # Kutuyu batch ve nesne boyutlarını içeren iç içe listelerle saklıyoruz.
            args['input_boxes'] = [[self.box]]
        # Processor'a gönderilecek prompt parametreleri sözlüğünü döndürüyoruz.
        return args

    # Görüntüyü ve kullanıcı seçimlerini ekranda gösteren fonksiyonu tanımlıyoruz.
    def show(self):
        # Henüz maske yoksa orijinal görüntüyü, varsa overlay sonucunu seçiyoruz.
        rgb = self.image if self.result is None else self.result
        # OpenCV'nin beklediği BGR kanal sıralamasına dönüştürüyoruz.
        view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        # Her noktanın koordinatını ve ona karşılık gelen etiketi birlikte dolaşıyoruz.
        for (x, y), label in zip(self.points, self.labels):
            # Pozitif noktalar için yeşil, negatif noktalar için kırmızı BGR renk seçiyoruz.
            color = (0, 220, 0) if label == 1 else (0, 0, 255)
            # Seçilen koordinata 7 piksel yarıçapında içi dolu bir daire çiziyoruz.
            cv2.circle(view, (x,y), 7, color, -1)
            # Noktanın daha belirgin görünmesi için beyaz ince kenarlık çiziyoruz.
            cv2.circle(view, (x,y), 7, (255,255,255), 1)
        # Tamamlanmış bir kutu varsa onu da görüntü üzerinde çiziyoruz.
        if self.box is not None:
            # Kutunun sol üst ve sağ alt köşe koordinatlarını ayrı değişkenlere alıyoruz.
            x1,y1,x2,y2 = self.box
            # Seçilen kutuyu iki piksel kalınlığında renkli bir dikdörtgen olarak çiziyoruz.
            cv2.rectangle(view, (x1,y1), (x2,y2), (255,200,0), 2)
        # Henüz tamamlanmamış bir sürükleme işlemi varsa geçici kutuyu gösteriyoruz.
        if self.start is not None:
            # Mouse'un başlangıç ve güncel konumu arasında dikdörtgen çiziyoruz.
            cv2.rectangle(view, tuple(self.start), tuple(self.end), (255,200,0), 2)
        # Görüntüyü belirlenen pencere çözünürlüğüne ölçekliyoruz.
        view = cv2.resize(view, (self.dw,self.dh))
        # Arayüzün aktif seçim moduna göre gösterilecek metni belirliyoruz.
        cv2.putText(view, 'BOX MODE' if self.box_mode else 'POINT MODE',
                    # Metnin konumunu, yazı tipini, boyutunu, rengini ve kalınlığını belirliyoruz.
                    (10,23), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
        # Hazırlanan görüntüyü OpenCV penceresinde gösteriyoruz.
        cv2.imshow(self.window, view)

    # Pencereyi güncelleyip klavye komutunu döndüren fonksiyonu tanımlıyoruz.
    def key(self):
        # Görüntüyü güncel prompt işaretleri ve maske ile yeniden çiziyoruz.
        self.show()
        # 20 milisaniye klavye girdisi bekliyor ve tuş kodunun alt 8 bitini alıyoruz.
        key = cv2.waitKey(20) & 0xff
        # Kullanıcının pencereyi kapatıp kapatmadığını kontrol ediyoruz.
        if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
            # Pencere kapatıldıysa çıkış komutu olarak q tuşunun kodunu döndürüyoruz.
            return ord('q')
        # B tuşuna basılıp basılmadığını kontrol ediyoruz.
        if key == ord('b'):
            # Nokta ve kutu modu arasında geçiş yapıyoruz.
            self.box_mode = not self.box_mode
            # Yarım kalmış kutu çiziminin geçici koordinatlarını temizliyoruz.
            self.start = self.end = None
        # R tuşuna basılıp basılmadığını kontrol ediyoruz.
        if key == ord('r'):
            # Tüm seçimleri ve mevcut görüntülenen maskeyi sıfırlıyoruz.
            self.reset()
        # Alınan tuş kodunu ana uygulamaya döndürüyoruz.
        return key
