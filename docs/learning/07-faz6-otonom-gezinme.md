# Faz 6 başlangıcı: otonom gezinme (simülasyon)

*Ortam: bulut (cloud). Yürüyen politikayla deneme Mac görevi MAC-57'de.*

Parçalar beklerken Faz 6'nın ilk adımı simülasyonda kuruldu (WP6-01).

## Ne yapıyor?

Robota artık "şu noktaya git, şu yöne dön, şu kadar yürü, dur" diye bir **görev**
verilebiliyor. Görev JSON dosyasıdır; örnek parkurlar `simulation/courses/` içinde:

- `square.json`: 1 m × 1 m kare çizip başladığı yere döner.
- `obstacle.json`: önündeki kutunun etrafından dolaşıp 2,2 m ileri gider.
- `doorway.json`: duvardaki 60 cm'lik kapıdan geçip arkasındaki noktaya gider.

## Güvenlik neden korunuyor?

Görev dili bilerek dar tutuldu: sadece `go_to`, `turn_to`, `walk`, `stop`.
Eklem, motor ya da hız sınırını aşan bir değer yazmak mümkün değil; tek bir hatalı
alan bütün görevi reddettirir. Gezinme katmanı sadece hız isteği (ileri hız, dönüş
hızı) üretir. Bu istek, elle kumandada olduğu gibi şifreli komut kanalından
`biped-runtime`'a gider; orada komut kapısı (sınır, yumuşak hızlanma, 0,5 s sessizlikte
dur), yürüme politikası ve güvenlik denetçisi devrededir. İleride bir yapay zekâ
planlayıcısı da sadece bu görev dilini kullanabilecek (ADR-0006).

## Engelden nasıl kaçıyor?

Gövdeden ±75° yelpaze hâlinde 31 mesafe ışını atılıyor (simülasyonda `mj_ray`).
Robot hedefe en yakın, robot genişliği kadar boş olan yönü seçer; önü daraldıkça
yavaşlar, tamamen kapalıysa yerinde döner. Her adımın süre sınırı var; takılırsa
"başarısız" der ve durur.

## Sonuçlar (bulut)

- Kinematik model (yürüyen robotun basit taklidi, politikanın ±0,06 rad/s yön
  kaymasıyla) üç parkuru da bitiriyor; gövde merkezi kutulardan en az 13 cm uzakta.
- Gerçek runtime ile bağlantı denendi (robot sadece ayakta duruyor): komutlar
  doğrulanıp kapıdan geçiyor, kapı hızı yumuşak artırıyor, hiçbir güvenlik biti yok.
- Ayrıntı: `docs/experiments/wp6-01/summary.json`.

## Sınırlar

- Robotun nerede olduğunu simülasyon söylüyor. Gerçek robotta konum tahmini
  (odometri, WP6-02) ve bir mesafe sensörü gerekiyor; sensör BOM'un 12. maddesi (WP6-03).
- Kinematik test yürüme kanıtı değildir; asıl ölçüm MAC-57'den sonraki Mac koşuları.

## Simülasyonun "sihirli" konumu olmadan (WP6-02)

Gerçek robot nerede olduğunu bilmez. Bu yüzden ikinci adımda gezinme, robotun
kendisinin bilebileceği şeylerle konum tahmin ediyor: jiroskoptan yön, komut
kapısının verdiği ileri hızdan gidilen yol (ölü hesap / dead reckoning). Kinematik
testte jiroskopta 0,005 rad/s hata ve %10 hız uyumsuzluğu varken bile üç parkur
bitiyor, son konum hatası 11 cm'nin altında. Yürüyen politikayla ölçüm: MAC-58.

## Rastgele parkurlar (WP6-05)

Elle çizilmiş üç parkuru geçmek yetmez. `scripts/nav_benchmark.py` her seferinde
farklı engellerle (2–5 kutu, hedef 2–3 m ileride) yüzlerce parkur üretip başarı
oranını ölçüyor. Bulutta kinematik testte 3 ToF sensörle 100 parkurdan 97'si geçti;
kalanlar sensörlerin arasındaki boşluklardan kenara fazla yaklaşma ve kutu
kümelerinde takılma. Yürüyen politikayla ölçüm: MAC-61.

## Hareket eden engeller (WP6-08)

Gerçek bir odada insanlar ve eşyalar yer değiştirir. Parkurdaki kutular artık iki
nokta arasında gidip gelebiliyor (en fazla 0,5 m/s) ve robota çarpınca onu
itebiliyor. Gezinme kodu değişmedi: engel hafızası, bir sensör kutunun artık orada
olmadığını görünce eski noktaları siliyor. Ölçüt şöyle: robot kutuya doğru
giderken 10 cm'den fazla yaklaşırsa hata; robot dururken kutu ona çarparsa bu
gezinmenin hatası sayılmaz (ama düşerse yine başarısız). Bulutta kinematik testte
1 hareketli kutuyla 100 parkurdan 92'si, 2 kutuyla 83'ü geçti (3 ToF sensör). Bu bir
başlangıç çizgisi: gezinme kodu kutunun nereye gideceğini henüz tahmin etmiyor.
Yürüyen politikayla ölçüm: MAC-64.

## Uzun görevler ve jiroskop sapması (WP6-09)

Tek hedef yerine artık "tur" var: 4 × 3,2 m'lik bir odada 3–5 durak, sonra başlangıç
noktasına dönüş (10 m civarı yol). Bu turlar gizli bir sorunu gösterdi: başlangıçta
kalibre edilse bile jiroskopta kalan küçük hata (0,005 rad/s) 1–2 dakikada robotun
yönünü ortalama 22° kaydırıyor ve robot eve dönemiyor. Çözüm: robot her durakta 2 saniye
duruyor; dururken jiroskobun gösterdiği şey sadece kendi hatası olduğu için bu hata
yeniden ölçülüp çıkarılıyor. Bulutta kinematik testte yön hatası 22°'den 8°'ye indi,
3 duraklı turlarda başarı 87/100'den 95/100'e çıktı. Yürüyen politikayla ölçüm: MAC-65.

**Mac'teki deneme bunu çürüttü (MAC-64/65).** Yürüyen robot, "dur" komutundan sonra da
birkaç saniye adım atıp dönmeye devam ediyor. Kod bu dönüşü jiroskop hatası sandı ve
konum tahmini bozuldu. Düzeltme (WP6-10): jiroskop her zaman hesaba katılıyor; hata
yalnızca jiroskop gerçekten sakin olduğunda yeniden ölçülüyor. Robot durduğunda adım
atmayı sürdürdüğü sürece eski (WP6-02) hesap kullanılıyor. Bulut modeli de artık durduktan
sonra sallanıyor; böylece bu tür hatalar Mac'e gitmeden görülebiliyor.

## Yazıyla komut vermek (WP6-12)

Robota artık düz cümleyle görev verilebiliyor: "2 metre ileri git, sola dön, 1 metre
ileri, 3 saniye bekle, eve dön" (İngilizce de olur). Cümle, güvenlik sınırları olan görev
formatına çevriliyor. Anlaşılmayan tek bir parça varsa ("dans et" gibi) ya da sınır aşılıyorsa
(5 m'den uzun tek hamle, geri geri yürüme) komutun tamamı reddediliyor ve robot hiç
kıpırdamıyor. İleride sesli komut ya da bir yapay zekâ asistanı da sadece bu cümleyi
üretecek; motorlara asla doğrudan erişmeyecek. Deneme:
`uv run python scripts/say_mission.py "2 metre ileri git, eve dön" --kinematic`.

## Duraklarda gerçekten durmak (WP6-13)

Yürüme politikası "dur" komutunda yerinde adım atmaya devam ediyor. Bu yüzden jiroskop
hiç sakin kalmıyor ve hatası ölçülemiyordu. Yeni bir runtime seçeneği (`--hold-still`)
komut yarım saniye sıfır kalınca eklemleri yavaşça ayakta duruş pozuna götürüyor;
yürüme yeniden başlayınca yavaşça geri bırakıyor. Güvenlik denetleyicisi yine her
komutu süzüyor, ona dokunulmadı. Bulut modelinde 3 duraklı turlarda başarı 78'den 96'ya
çıktı, yön hatası 27°'den 6°'ye indi. Asıl soru, yürüyen politikanın duruştan sonra düzgün
yeniden yürüyüp yürüyemeyeceği; bunu Mac'teki MAC-68 gösterecek.

**Sonuç (Mac, MAC-69):** politika duruştan sonra düzgün yeniden yürüyor. 3 duraklı turların
19/20'si, engelli parkurların 40/40'ı geçti; hiç düşme yok.

## Görevi robotun dışından yönetmek (WP6-15, 16, 17)

Şimdiye kadar gezinme kodu simülatörün içinde çalışıyordu. Gerçek robotta bu mümkün değil;
bu yüzden görev programı artık ayrı bir program. Robotu yalnızca robotun kendisinin
gönderdikleriyle tanıyor: jiroskop, izin verilen hız ve üç mesafe sensörü. Aynı komut
hem simülasyondaki hem de ileride gerçek robotu sürecek; yalnızca adres değişecek.

İki terminal gerekiyor. Birincisi robotu oynuyor (politika dosyası yalnızca Mac'inde):

```bash
uv run python scripts/sim_robot.py simulation/courses/obstacle.json --port 9870 --controller policy:runs/mac54/policy.bpml -- --joint-feedback commanded --hold-still 0.5:0.5
```

İkincisi görevi veriyor. Yazdığı adresi tarayıcıda açarsan robotu canlı izlersin:

```bash
uv run python scripts/robot_mission.py 127.0.0.1:9870 --say "2 metre ileri git, eve dön" --odom-vx-gain 1.11 --dashboard
```

Bir şey ters giderse ne olur?

- Bir mesafe sensörü susarsa robot durur. 3 saniye içinde düzelmezse görev biter. Susan
  sensör asla "yol boş" sayılmaz.
- Robottan 0,3 saniye haber gelmezse "dur" denir, 1 saniyede görev bırakılır.
- Ağ yavaşlayıp haberler geç gelmeye başlarsa robot yine durur: eski veriyle yürümez.
- Güvenlik denetçisi motorları kapatırsa görev hemen biter.
- Görev programı çökerse robot kendi kendine durur: 0,5 saniye komut gelmemesi yeter.

**Her görevde robot programı yeniden başlar.** Robot, ona ilk komut veren programa kilitlenir;
başkası araya giremesin diye (ADR-0014). İkinci bir görev için birinci terminali kapatıp
yeniden aç.

**Bilmen gereken:** Görev programının "bitti" demesi kendi tahminidir. Gerçekte ne olduğunu
simülasyonda birinci terminal yazar; gerçek robotta bunu gözünle görmen gerekir.

**Robot beklerken artık sabit duruyor (WP6-22).** Önceden yerinde adım atıp dönüyordu: 15
saniyede 87° (bulut). Şimdi `--hold-still` ile açılıştan bir saniye sonra duruyor ve görev programı
bağlanana kadar kıpırdamıyor. O ilk saniyede 3–8° dönüyor (bulut ve Mac).

**Bilinen sorun:** Mac'te referans politikayla robot, kapıdan geçmek yerine üç denemenin üçünde de duvarın
etrafından dolaştı. Görevi bitirdi, çarpmadı; ama bir denemede duvara 10 cm'den biraz fazla yaklaştı. Nedeni:
robot yürümeye başlarken 4–8° sağa savruluyor ve duvarın sağını daha boş sanıyor. Denenen ayar kapıyı
düzeltti ama hareketli kutulara fazla yaklaştırdı; o yüzden alınmadı (WP6-23).

**Sonuç (bulut, WP4-43):** bulutta eğitilen yürüyen robotla kare, engel, kapı ve yazılı
görevin dördü de geçti. Düşme, çarpma ve güvenlik uyarısı yok; konum hatası 5–19 cm.
Rastgele parkurların da 40/40'ı geçti. Mac'te referans politikayla da dört görev geçti (MAC-71).

*Ortam: bulut, simülasyon. Mesafe sensörünün sürücüsü gerçek sensörde hiç çalışmadı.*
