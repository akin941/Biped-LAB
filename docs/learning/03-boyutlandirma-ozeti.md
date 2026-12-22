# Kendi robotumuzun boyutlandırması: özet (WP4-01, WP4-42, G4.1)

## Bugünkü robot (2026-12-22): 1,17 kg, 10 × DS3218MG
Servo sınırı: 1,96 N·m (6 V, satıcı verisi). Torklar referans politikadan (Mac, MAC-54,
zorlaştırılmış yürüyüş testi).

| Eklem | Yürürken en yüksek tork | Pay (sınır / en yüksek) | 2× pay var mı? |
|---|---|---|---|
| Kalça yaw | 0,42 N·m | 4,7× | evet |
| Kalça roll | 1,05 N·m | 1,9× | **az farkla hayır** |
| Kalça pitch | 1,08 N·m | 1,8× | **az farkla hayır** |
| Diz | 1,00 N·m | 2,0× | sınırda |
| Bilek pitch | 0,84 N·m | 2,3× | evet |

- **Hız payı da 2× değil:** diz ve kalça pitch zamanın %95'inde 5,2 rad/s'nin altında;
  servonun boşta hızı 7 rad/s. Eğitim bu sınırla yapıldı ve robot yürüyor, ama fazla payı yok.
- **Güç:** yürürken ortalama 2,5–3,2 A, en fazla 7,9 A; pil ~18–22 dakika (bulut, WP4-42).
- **Senden istenen karar (G4.1):** ölçüt "en az 2× pay" diyor. Bu servo iki eklemde
  1,8–1,9×'te kalıyor. Simülasyonda sorun çıkmıyor; önerim bunu kabul etmek ve satın
  almayı önce tek servoluk deneme setiyle başlatmak. Kabul etmezsen daha güçlü (ve pahalı)
  servo ya da daha hafif gövde gerekir.

Aşağısı ilk taslağın (0,51 kg) hesabıdır; tarihçe olarak duruyor.

---

**Ortam:** statik hesaplar bulutta, yürüme tabanlı tahminler GitHub Linux CI'da
(gha-linux) yapıldı. Hepsi simülasyon; donanım ölçümü yok. Ayrıntı:
`docs/experiments/2026-10-26-wp4-01-sizing.md`.

## Tasarım (biped_v1, taslak)
- Boy ~25 cm, kütle ~0.51 kg, 10 eklem (her bacakta kalça yaw/roll/pitch, diz, bilek).
- Sadece basit kutu geometrisi; Microduck parçası yok.
- Servo yeri tutucu: XL330 sınıfı (0.52 N·m, 18 g). Gerçek seçim WP4-03'te.

## Nasıl hesapladık
1. Robot dururken her eklemin taşıdığı tork (tek ayak ve çift ayak üzerinde).
2. Microduck'ın resmi yürüme politikasının simülasyondaki eklem torklarından bir
   "dinamik çarpan" çıkardık ve bizim robota ölçekledik.
3. Gereken değer = tahmini yürüme tepe değeri × 2 (güvenlik payı).

## Sonuç
| Eklem | Gereken tork (2× pay) | Yer tutucu servo yeter mi? |
|---|---|---|
| Kalça yaw | 0.21 N·m | evet |
| Kalça roll | 0.35 N·m | evet |
| Kalça pitch | 0.37 N·m | evet |
| **Diz** | **0.68 N·m** | **hayır** (0.52 N·m; ısınma riski de var) |
| Bilek | 0.44 N·m | evet (pay az) |

- Ortalama elektrik gücü ~7.7 W; 2S 500 mAh pil ile ~23 dk yürüme (varsayımlı).
- **Karar gerektiren nokta:** diz için en az ~0.7 N·m ve ~10 rad/s verebilen daha
  güçlü bir servo sınıfı gerekiyor. Bu, satın alma değil; WP4-03'te seçenekleri
  fiyatıyla birlikte sana sunacağım.
- Bu tahminler, kendi robotumuz için politika eğitildiğinde (G4.3, Mac) gerçek
  simülasyon ölçümleriyle yenilenecek.
