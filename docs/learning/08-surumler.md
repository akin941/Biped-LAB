# Sürümler: v1, v2, v3

**Tarih:** 2026-12-23. **Ortam:** hepsi simülasyon; gerçek robotta hiçbiri çalışmadı.

| Sürüm | Ne yapar | Durum |
|---|---|---|
| **v1 Walker** | Yürür, sabit engellerden kaçar, yazıyla verilen görevi yapar | Donduruldu, değişmez |
| **v2 Listener** | v1 + sesli komut, "beni takip et", eşya tanıma ve öğrenme | Geliştiriliyor |
| **v3** | 1 metreden uzun, takla atan robot | Sırada; yalnızca bilgisayarda |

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

## Takla neden v2'de yok?
Bugünkü servolarla robot yerden yaklaşık 0,04 saniye kesiliyor (bulut, simülasyon). Bu yüzden takla, güçlü motorlu v3'te.
