# Faz 4 (kendi robotumuz simülasyonda): durum özeti

**Tarih:** 2026-12-22. **Ortam:** her satırda yazıyor. Hepsi simülasyon; donanım
için kanıt değildir. Hiçbir şey satın alınmadı.

## Kapılar
| Kapı | Ne istiyor | Durum |
|---|---|---|
| G4.1 | Boyutlandırma hesapları (tork, hız, güç; 2× pay) | Kabul ettin (22 Aralık): servo kalçada 2× yerine 1,8–1,9× pay bırakıyor (ADR-0017, `03-boyutlandirma-ozeti.md`). |
| G4.2 | Kendi MJCF modelimiz, 10 eklem, 20–30 cm | Tamam (bulut, GitHub Linux CI). |
| G4.3 | Rastgeleleştirmeyle yürüyen politika, itme/sürtünme/gecikme raporu | Tamam (Mac: MAC-14, seçilen servoyla MAC-54/55). |
| G4.4 | Rust programı simülasyonu 50 Hz'de, güvenlik denetçisiyle sürüyor | Tamam (GitHub Linux CI + Mac). |
| G4.5 | Malzeme listesi ve servo seçimi, fiyatıyla | Servo seçildi: **10 × DS3218MG** (23 Kasım). **Şimdilik satın alma yok** (kararın, 22 Aralık). |

## Robotun bugünkü hâli (`biped_ds3218b_heavy`)
- 1,17 kg. Bu ağırlık, hazır alüminyum servo braketleri de sayılarak bulundu.
- Servolar açı bilgisi geri vermiyor. Politika bu yüzden ölçülen açı yerine
  gönderdiği hedefleri kullanıyor; gövdeyi IMU ile ölçüyor.
- Servolara doğrudan Pi değil, ayrı bir kart (RP2040) hükmediyor. Eğilme, düşük pil
  ve sessiz kalan Pi durumlarında servo sinyalini o kart kesiyor. Kod hazır, gerçek
  kartta hiç denenmedi.

## Yürüme politikası: MAC-76
- 23 Aralık'tan beri referans bu: MAC-54'ün, kendi sağ-sol aynasıyla ortalaması. Yeni eğitim yok.
- MAC-54 yürümeye başlarken 4–5° sağa savruluyordu; bu politika ~1° içinde kalıyor. Robot artık
  kapıdan geçiyor, duvarın etrafından dolaşmıyor (Mac, MAC-76).
- Voltaj düşüşü, itme, gecikme ve 5 mm engebe sınavlarını da düşmeden geçti (Mac, MAC-77).

- 0,15 ve 0,25 m/s'de istenen hızın en az %87'si, hiç düşme yok (Mac).
- Hiçbir eklem 1,08 N·m'yi aşmıyor; servonun sınırı 1,96 N·m.
- %15'e varan voltaj düşüşünde, itmelerde, 20–60 ms gecikmede ve 5 mm engebede de
  düşmüyor (Mac, MAC-55 ve MAC-77).
- **Bilinen sınır:** 10 mm engebede 8 denemenin 4'ünde düşüyor (MAC-54: 3–5). Bunu düzelten
  eğitimler düz yürüyüşü bozduğu için politika değiştirilmedi. Şimdilik düz zemin.
- **Bilinen sınır:** "dur" komutunda yerinde adım atmayı sürdürüyor. `--hold-still`
  seçeneği robotu gerçekten durduruyor (Mac, MAC-69).

## Güç: ne kadar akım, ne kadar pil? (WP4-42; bulut ve Mac, simülasyon)
- Ayakta 1 A, yürürken ortalama 2,5–3,2 A, en fazla 7,2 A (Mac, referans politika; bulutta 7,9 A). 1200 mAh pil ayakta ~44,
  yürürken ~18–22 dakika yeter.
- Listedeki 10 A'lik regülatör yürüyüşe yetiyor, ama payı az. Dört servo birden
  zorlanırsa 10 A dolar. Bu yüzden robot önce askıda denenecek ve akım ölçülecek.
- Bu sayılar satıcının servo verilerine dayanıyor; gerçek servoda ölçülmedi.

## Karar bekleyen bir şey yok
- Satın almaya karar verdiğinde ilk adım küçük tutulabilir: bir servo ve bir Pico'luk deneme
  seti (`hardware/bom/bench_test_wp5_11.md`). Fiyatlar kasımdan; o gün yeniden bakılmalı.
- Referans politikanın yedeği sonra iCloud'a ya da Google Drive'a konacak (MAC-70).
