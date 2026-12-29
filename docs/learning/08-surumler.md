# Sürümler: v1, v2, v3

**Tarih:** 2026-12-23. **Ortam:** hepsi simülasyon; gerçek robotta hiçbiri çalışmadı.

| Sürüm | Ne yapar | Durum |
|---|---|---|
| **v1 Walker** | Yürür, sabit engellerden kaçar, yazıyla verilen görevi yapar | Donduruldu, değişmez |
| **v2 Listener** | v1 + sesli komut ve "beni takip et" (simülasyonda çalışıyor), eşya tanıma ve öğrenme | Geliştiriliyor |
| **v3** | 1,22 metrelik robot; hedef takla | Yürüyor, ters ve düz takla atıyor; yalnızca bilgisayarda |

## Nasıl çalışıyor?
Üçü de aynı yazılımı kullanır. Her robotun `robots/` içinde bir **paketi** var: gövdesi, motorları, sensörleri, hangi
yürüme politikasını kullandığı ve neler yapabildiği orada yazar. Bir düzeltme yapınca hepsi yararlanır.

```bash
uv run bipedlab robot list
```

Sürümü sanal robot olarak başlat (v1'i ya da v2'yi seç):

```bash
uv run bipedlab robot sim v1 --course doorway
```

İkinci terminalde görev ver:

```bash
uv run python scripts/robot_mission.py 127.0.0.1:9870 --say "2 metre ileri git, eve dön" --package v1
```

## v2 ile konuşmak
Birinci terminalde sanal robotu başlat:

```bash
uv run bipedlab robot sim v2
```

İkinci terminalde konuş (ilk seferde ses modeli iner, yaklaşık 500 MB; Mac mikrofon izni sorar):

```bash
uv run --extra voice python scripts/talk.py 127.0.0.1:9870 --mic
```

Mikrofonsuz denemek için `--mic` yazma; cümleleri klavyeden yazarsın.

- **Anladıkları:** "iki metre ileri git", "bir buçuk metre ileri git", "sola dön", "sağa otuz derece dön", "arkana dön",
  "üç saniye bekle", "eve dön", "dur", "pilin ne kadar". Art arda da söyleyebilirsin: "iki metre ileri git sonra sola dön".
- **Emin değilse kıpırdamaz**, "Anlamadım" der. "İleri gitme" gibi olumsuz cümleleri yanlışlıkla yapmaz.
- **Sesin bilgisayarından çıkmaz** ve kaydedilmez.
- **"Dur" acil durdurma değildir:** duyup durması yaklaşık iki saniye sürer. Gerçek robotta elinde ayrı bir acil durdurma
  anahtarı olacak.

*Ortam: bulut, simülasyon, yapay ses. Senin sesinle deneme MAC-79'da.*

## "Beni takip et"
Simülasyonda bir insan yürüsün, robot onu izlesin. Birinci terminal:

```bash
uv run python scripts/sim_robot.py simulation/courses/square.json --robot v2 --person "[[1.2,0],[3,0],[3,2]]"
```

İkinci terminal; açılınca "beni takip et" yaz:

```bash
uv run python scripts/talk.py 127.0.0.1:9870 --eyes 9880
```

- Yaklaşık 1 metre arkanda durur, engellerden kaçar. "Dur" ya da "takip etmeyi bırak" deyince bırakır.
- Seni 1 saniye göremezse durup son gördüğü yere bakar; 10 saniye göremezse "Seni kaybettim" der.
- Seni yerinden ve kıyafetinin renginden tanır. **Aynı renk giyinen iki kişiyi karıştırabilir.**
- **Yavaş yürümelisin:** bu gövde saniyede en fazla 20 cm yürüyor. Normal yürüyüşüne yetişemez.

*Ortam: bulut, simülasyon. Kamera da simüle; gerçek görüntüyle insan tanıma sıradaki iş.*

## "Bu ne?"
Bilgisayarının kamerasıyla dene (ilk seferde modeller iner, yaklaşık 60 MB; Mac kamera izni sorar):

```bash
uv run --extra vision python scripts/talk.py 127.0.0.1:9870 --camera
```

- Bir eşyayı kameraya göster, "bu ne" yaz: "Bu bir bardak." Emin değilse "Sanırım" der.
- "Ne görüyorsun" deyince gördüklerini sayar: "İki sandalye ve bir bardak görüyorum."
- 80 yaygın şeyi tanır: bardak, şişe, telefon, kitap, sandalye, kedi gibi. Listede olmayanları öğretirsin.
- Görüntü bilgisayarından çıkmaz ve kaydedilmez.

*Ortam: bulut, 200 gerçek fotoğraf. Söylediği eşya adlarının %78'i doğru; çok küçük olmayan eşyaların %72'sini buluyor.
Gerçek kamerayla deneme MAC-80'de.*

## Öğretmek: "bu benim anahtarım"
Aynı programda eşyayı kameraya yakın ve ortada tutup söyle:

- "Bu benim anahtarım" ya da "bunun adı pamuk". Robot birkaç kareye bakıp öğrenir, sonra "bu ne" deyince
  "Bu senin anahtarın" der.
- **İki farklı yerde öğret.** Bir yerde öğretince eşyaların %81'ini, iki yerde öğretince %91'ini tanıyor.
- **Çok benzeyen eşyayı karıştırabilir:** başkasının benzer bardağını üç seferde bir seninki sanıyor.
- Öğrettiklerin yalnızca bilgisayarında durur: `~/.local/share/bipedlab/things.json`. İçinde resim yok, isim ve
  sayılar var. Dosyayı silersen hepsini unutur.

*Ortam: bulut, 50 gerçek eşyanın 2.200 karesi. Senin eşyalarınla deneme MAC-81'de.*

## Cihaza yüklemek
Aşağıdaki komut, seçtiğin sürümü Raspberry Pi için tek dosya hâline getirir. İçinde robot programı, yürüme politikası ve
başlatma komutu vardır.

```bash
uv run bipedlab robot pack v1
```

Bu paket gerçek bir Pi'de henüz denenmedi. Motorlara ilk kez güç vermek senin onayını ister.

## v1 kaybolmaz
- v1'in dosyalarının parmak izi paketinde yazılı. Biri değişirse testler kırmızıya döner.
- v1'in tam hâli `c74023e` kaydında durur; istenirse aynen geri alınır.

## v3'ün gövdesi
- **1,22 metre, yaklaşık 24 kilo**, v1 ile aynı 10 eklem. Bu yüzden aynı yazılım ve eğitim altyapısını kullanır.
- **Motorlar gerçekten satılan ürünler:** kalça ve dizde 6 × RobStride 04, diğer eklemlerde 4 × RobStride 03.
- **Yapılsaydı maliyeti:** kargo ve vergiyle yaklaşık 250.000–430.000 TL. Vergi kısmı kaba tahmin; satın alma planlanmıyor.

## v3 yürüyor
Önce sana 29 Aralık'ta gönderilen `policy.bpml` dosyasını `runs/v3/` klasörüne koy; eskisinin yerine geçer (büyük dosyalar
GitHub'a yüklenmiyor). Sonra:

```bash
uv run bipedlab robot sim v3
```

- **Hızı:** saniyede 40 santim. Eğitim ortamında 72 santime çıkıyor; robot programında bu sınır henüz yükseltilmedi.
- **Dengesi:** saniyede 1,4–2,6 metrelik ani itmelerin 1536'sından 1315'inde ayakta kalıyor. Önceki yürüyüşü 258'inde kalıyordu.
- **Olduğu yerde dönüyor ve duruyor.** Beklerken dengesini korumak için yerinde küçük adımlar atıyor ve dakikada
  yaklaşık 70 santim kayıyor. Yana yürümesi hâlâ yavaş: istenenin yarısı.
- **Henüz yok:** engellerden kaçma, ses, kamera. Bunlar küçük robota göre ayarlı.

*Ortam: bulut, simülasyon.*

## v3'ün neden kolu yok?
Kollu bir gövde de yapıp eğittik: her kolda omuzda iki, dirsekte bir motor. Aynı itmelerde, 1536 denemede ayakta kalan:

| Gövde | Ayakta kalan |
|---|---|
| Kolsuz | 1333 |
| Kollu, kollar sabit | 1344 |
| Kollu, kollar sallanıyor | 1338 |

- **Kollar dengeye ölçülebilir bir katkı yapmadı.** Aradaki fark, aynı gövdenin iki eğitimi arasındaki farktan çok küçük.
  Robotu ayakta tutan şey doğru yere hızla adım atması; bunu sert itmelerle eğitince öğrendi.
- Kollar 4 kilo ve yaklaşık 1.200–1.850 dolar ekliyor. Bu yüzden v3 kolsuz kalıyor; kollu gövde projede hazır duruyor.
- **Denenmedi:** robotu döndüren itmeler, kollarla takla, eşya taşıma. Kollar orada işe yarayabilir.

*Ortam: bulut, simülasyon.*

## Takla yapabilir mi?
| | v1 / v2 gövdesi | v3 |
|---|---|---|
| Zıplama | 0,04 saniye havada | 0,77 saniye havada, ayakta iniyor |
| Ters takla | olmaz | **Oluyor:** 192 denemenin 188'inde ayakta ve sakin bitiyor |
| Düz takla | olmaz | **Oluyor:** 192 denemenin 192'sinde |

- **Eğitilen ilk taklaları geri çektik.** Yalnızca simülasyonun 5 milisaniyelik kaba adımında ayakta bitiyorlardı; adım
  inceltilince hepsi düştü. Yenileri, hiç eğitilmedikleri 1 milisaniyelik adımda da ayakta bitiyor (191 ve 192).
  Yürüyüşte böyle bir sorun yok, onu da sınadık.
- Ağırlık, zemin ve gecikme rastgele değişince ters takla 192'de 187, düz takla 188 kez tutuyor.
- Motorlar üreticinin verdiği sınırı hiç aşmıyor. Ama 5,6 kW anlık güç istiyor; pil ve kabloların bunu taşıyıp
  taşımayacağı hesaplanmadı.
- **Takla yalnızca eğitim ortamında çalışıyor.** Robot programının güvenlik denetçisi 45 dereceden fazla yatan robotun
  motorlarını kapatır. Bunu takla için gevşetmedik.

*Ortam: bulut, simülasyon.*
