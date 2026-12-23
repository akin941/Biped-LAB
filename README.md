# Biped Robotics Lab

İki ayaklı robotlar için simülasyon öncelikli bir laboratuvar. İlk hedef, açık kaynak
**Microduck** robotunu (Pollen Robotics) simülasyonda anlamak ve çalıştırmak. Asıl
hedef, buradan öğrenilenlerle **tamamen özgün** bir iki ayaklı robotu önce simülasyonda,
sonra gerçek donanımda geliştirmek.

> Agents / English readers: start with [AGENTS.md](AGENTS.md).

## Şu an neredeyiz?

**Kendi robotumuz simülasyonda yürüyor, engellerin arasından kendi başına geçiyor ve
yazıyla verilen görevleri yapıyor. Gerçek robot henüz yok: şimdilik parça alınmayacak.** Güncelleme: 2026-12-22.
Ayrıntılı durum: [yol haritası](docs/roadmap/ROADMAP.md) ve [görev listesi](docs/roadmap/BACKLOG.md).

| Ne | Durum | Nerede doğrulandı |
|---|---|---|
| Microduck'ın resmi modeli ve politikaları bizim çalıştırıcımızda | ✅ çalışıyor; resmi yürüme politikası hız eşiğini (G1.3) geçemiyor, bu politikanın sınırı | GitHub Linux |
| Telemetri kaydı ve tek dosyalık HTML rapor | ✅ | GitHub Linux |
| Microduck için sıfırdan PPO eğitimi (G3.3) | ✅ gerçekçi motor modeliyle yürüyor; dönüş hâlâ açık konu | Mac (M5) |
| Kendi robotumuz: 1,17 kg, 10 eklem, 10 × DS3218MG servo | ✅ yürüyor: istenen hızın en az %87'si, düşme yok, düz gidiyor (MAC-76). Sınır: 5 mm'ye kadar engebe (MAC-77). Bulutta ayrıca eğitilen ikinci bir politika da yürüyor (WP4-43) | Mac (M5), bulut |
| Rust çalışma zamanı ve güvenlik denetleyicisi (G4.4) | ✅ 50 Hz, eğitilmiş politikayla | GitHub Linux + Mac (M5) |
| Otonom gezinme: 3 mesafe sensörü, konum tahmini | ✅ 40 rastgele parkurun 40'ı, 3 duraklı turların 19/20'si (MAC-63, MAC-69). Hareketli iki kutuyla zayıf: 25/40 | Mac (M5), simülasyon |
| Türkçe/İngilizce yazılı komut ("2 metre ileri git, eve dön") | ✅ (MAC-67) | Mac (M5), simülasyon |
| Görev programı ayrı süreçte: gerçek robottaki gibi yalnızca ağdan gelen bilgiyle çalışıyor (ADR-0016) | ✅ yürüyen robotla 4 görevin 4'ü (MAC-71) | Mac (M5) + bulut, simülasyon |
| Canlı izleme sayfası (`--dashboard`) | ✅ yürüyen robotla çalışıyor; siz daha bakmadınız (MAC-05/71) | bulut, simülasyon |
| Güvenlik kartı (RP2040) yazılımı | ✅ kod ve testler hazır, gerçek kartta denenmedi | bulut / GitHub Linux |
| Malzeme listesi ve servo seçimi (G4.5) | ✅ servo seçildi; şimdilik satın alma yok (22 Aralık kararınız) | — |
| Fiziksel robot (Faz 5) | ⏸️ beklemede (onayınız olmadan satın alma yok) | — |

## Sürümler

**v1** (yürüyen, engellerden kaçan, yazıyla görev alan robot) donduruldu. Şimdi **v2** geliştiriliyor: sesli komut, "beni
takip et", eşya tanıma. **v3** 1 metreden uzun, takla atan bir simülasyon robotu olacak. Hepsi aynı altyapıyı kullanır;
sürümü yüklerken seçersiniz: [sürümler rehberi](docs/learning/08-surumler.md).

## Hızlı başlangıç (Mac'te)

```bash
brew install uv
git clone https://github.com/akin941/Biped-LAB.git && cd Biped-LAB
uv sync --all-extras
uv run python scripts/fetch_upstream.py microduck_rl     # resmi modeli sabit sürümden indir
uv run pytest                                            # testler
uv run bipedlab inspect microduck                        # robotun eklemleri, motorları
uv run bipedlab stand toy                                # bizim basit robot ayakta duruyor mu?
uv run mjpython -m bipedlab.cli view microduck           # 3B pencere (yalnızca Mac/ekranlı makine)
```

## Belgeler

- [Temel kavramlar (Türkçe)](docs/learning/01-temel-kavramlar.md): MuJoCo, PPO, ONNX, Rust neden var?
- [Faz 4 durum özeti (Türkçe)](docs/learning/06-faz4-durumu.md): hangi kapı geçti, senden ne bekleniyor
- [Otonom gezinme (Türkçe)](docs/learning/07-faz6-otonom-gezinme.md): robot engellerden nasıl kaçıyor, yazıyla nasıl yönetiliyor
- [Faz 0 raporu (Türkçe)](docs/reports/PHASE0_RAPOR.md)
- [Araştırma özeti](docs/research/SUMMARY.md) ve ayrıntılı raporlar
- [Mimari](docs/architecture/ARCHITECTURE.md), [teknoloji kararları](docs/architecture/TECH_DECISION_MATRIX.md), [ADR'ler](docs/decisions/README.md)
- [Riskler](docs/roadmap/RISKS.md), [güvenlik ve emniyet](docs/security/SECURITY_AND_SAFETY.md), [test stratejisi](docs/testing/TESTING_STRATEGY.md)

## Lisans

Bu depo Apache-2.0'dır. Microduck'ın 3B mesh dosyaları (CC BY-NC-SA 4.0, ticari olmayan)
bu depoya **konmaz**; testler sırasında sabitlenmiş sürümden indirilir. Bkz. [NOTICE](NOTICE),
[ADR-0004](docs/decisions/ADR-0004-licensing.md).
