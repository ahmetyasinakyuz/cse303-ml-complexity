# CSE303 · MAGIC Telescope sınıflandırma deneyi

Bu deney, aynı teleskop olaylarını sınıflandırırken Logistic Regression, KNN ve Random Forest’ın eğitim süresi, tahmin süresi, bellek kullanımı, tahmini enerji tüketimi ve başarısının eğitim kümesi büyüdükçe nasıl değiştiğini ölçer. Depo, “Comparative Analysis of Machine Learning Classifiers: Time, Memory, Energy, and Predictive Performance on the MAGIC Gamma Telescope Dataset” başlıklı CSE303 dönem projesi raporunun kodunu ve raporda kullanılan 75 koşumun kayıtlı sonuçlarını içerir.

| Dosya veya klasör | İçerik |
|---|---|
| `main.py` | Komut satırı girişi (`prepare`, `baseline`, `run`, `verify`, `summary`); koşum sırası ve sonuç doğrulaması |
| `dataset.py` | Veriyi indirir, sağlama toplamını denetler ve grup bazlı bölmeleri üretir |
| `models.py`, `config.toml` | Üç modelin sabit ayarları, tohumlar ve ölçüm penceresi |
| `measurement.py`, `experiments.py` | Faz bazında süre, bellek ve enerji ölçümü; tek bir koşumun yürütülmesi |
| `summary.py` | Tekrarlar arası ortalama ve örnek standart sapma |
| `reporting/plot_results.py` | Rapordaki altı şekli kayıtlı CSV’lerden üretir |
| `results/` | 75 koşumun ham satırları, özet, baseline, ortam ve bellek kontrolü kayıtları |
| `tests/` | Bölme, enerji hesabı, modeller, çalıştırıcı ve özet için regresyon testleri |

## 1. Ortamı kur ve veriyi incele

Python 3.13 ile proje klasöründe çalış. Aşağıdaki komutlar macOS ve Linux içindir. İlk kurulum ve veri indirme internet bağlantısı gerektirir. Veri dosyası depoda tutulmaz; ilk kullanımda OpenML’den `data/` klasörüne indirilir.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py prepare
python main.py verify
```

`verify` kayıtlı 75 koşumu denetler ve ölçüm başlatmaz. Beklenen son satır: `Doğrulandı: 75 benzersiz koşum, bağımsız bölmeler, metrikler ve iki ölçüm penceresi.`

**İlk kontrol.** [Veri profilinde](results/dataset_profile.json) 19.020 kayıt, 10 sayısal özellik, 12.332 gama olayı (`g`), 6.688 hadron olayı (`h`) ve sıfır eksik değer görmelisin. Veri, Monte Carlo benzetimiyle üretilmiş teleskop olaylarından oluşur. Model, her olayın sayısal görüntü özelliklerinden gama sinyali olup olmadığını tahmin eder. OpenML dosyasındaki `class:` hedef sütunudur. Kayıt kimliği `ID` girdilerden çıkarılır. İndirme sırasında sabitlenen MD5 özeti kontrol edilir. [OpenML veri seti 1120, sürüm 1](https://www.openml.org/d/1120) · [UCI veri açıklaması](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope)

Her tekrar sınıf oranını koruyan bir %80 eğitim / %20 test bölmesiyle başlar. On özellikte birebir eşit kayıtlar aynı grupta tutulur. Veride 18.905 farklı özellik vektörü ve ikişer kez geçen 115 vektör vardır. Her sınıfın grupları tohumla karıştırılır. Önce test, ardından iç içe eğitim altkümeleri sınıf başına gözlem sayısına göre bütün gruplardan seçilir. Böylece 19.020 kaydın tamamı korunur. Tohumlar 42, 43, 44, 45 ve 46’dır. Aynı tohumda üç model ve beş eğitim büyüklüğü **aynı 3.804 test olayını** kullanır. Her test kümesinde 2.466 gama ve 1.338 hadron vardır.

| Eğitim havuzunun yüzdesi | Eğitim olayı | Test olayı |
|---:|---:|---:|
| %20 | 3.043 | 3.804 |
| %40 | 6.086 | 3.804 |
| %60 | 9.130 | 3.804 |
| %80 | 12.173 | 3.804 |
| %100 | 15.216 | 3.804 |

## 2. Üç modeli aynı veride çalıştır

Bu adım isteğe bağlıdır. Teslim edilen baseline kaydını koruyarak yeni bir örnek almak için ayrı bir çıktı klasörü kullan.

```sh
python main.py baseline --output results/tekrar
```

Bu adım 42 tohumuyla eğitim havuzunun tamamını kullanır. [İlk karşılaştırma](results/baseline.csv) her modelin bir eğitim ve bir tahmin çağrısını, test metriklerini ve hata matrisini içerir. Eğitim süresi modelin kurulmasını ve varsa ölçekleyicinin eğitimini kapsar. Tahmin süresi, eğitilmiş modelin 3.804 olayın tamamı için tahmin üretme süresidir.

| Model | Sabit ayarlar | Veri hazırlığı |
|---|---|---|
| Logistic Regression | L-BFGS, C = 1, en fazla 1.000 iterasyon | StandardScaler |
| KNN | 5 komşu, Öklid uzaklığı, tam arama, eşit oy | StandardScaler |
| Random Forest | 100 ağaç, Gini, her bölmede özellik sayısının karekökü | Özgün sayısal özellikler |

LR ve KNN için ölçekleyici pipeline içindedir. Ortalama ve standart sapma, her seferinde yalnız o koşumun eğitim alt kümesinden öğrenilir. Tohumlar, model ayarları ve ölçüm penceresi [deney konfigürasyonunda](config.toml) yer alır.

Pozitif sınıf gama sinyalidir (`g`). **Accuracy** bütün test olaylarında doğru tahmin oranıdır. **Precision**, sinyal olarak işaretlenen olayların ne kadarının gerçekten sinyal olduğunu, **recall** ise gerçek sinyallerin ne kadarının bulunduğunu gösterir. **F1**, precision ve recall’un harmonik ortalamasıdır. `tn`, `fp`, `fn` ve `tp` sütunları bu değerleri yeniden hesaplamaya izin verir.

## 3. Kaynak ölçümünü ve 75 koşumu çalıştır

Bu adım da isteğe bağlıdır ve 75 koşumu baştan ölçer. Komutlar, kayıtlı sonuçların üzerine yazmamak için ayrı bir çıktı klasörü kullanır.

```sh
python main.py run --output results/tekrar
python main.py verify --output results/tekrar
```

Her tohumda üç model beş eğitim büyüklüğünde çalışır. Koşum sırası sabit bir tohumla karıştırılır. Her koşum ayrı bir Python sürecinde, aynı bilgisayarda, CPU üzerinde ve model başına tek hesaplama iş parçacığıyla yürür. [Ham sonuçlarda](results/raw_results.csv) her satır bir model, bir eğitim yüzdesi ve bir tohuma karşılık gelir. Aşama 2’deki üç ön koşum bu 75 satıra dahil edilmez.

**Süre ve enerji.** Eğitim ve tahmin ayrı CodeCarbon oturumları kullanır. İki saniyeden kısa işler aynı ölçüm penceresinde tekrarlanır. Her eğitim çağrısı yeni bir model kurar. Her tahmin çağrısı aynı eğitilmiş modeli ve aynı test kümesini kullanır. Toplam süre ve enerji tamamlanan çağrı sayısına bölünür. Her konfigürasyon için beş deney tekrarı, beş ayrı bölme tohumuna karşılık gelir. Pencere içi çağrılar tek satırda birleştirilir. Farklı tohumların test kümeleri kısmen örtüşebilir. Beş satır arasındaki değişkenlik hem veri bölmesinin etkisini hem de ölçüm dalgalanmasını içerir. Metrik hesaplama, veri indirme ve modelin boyutunu ölçme zaman pencerelerinin dışındadır.

Bu makinede CodeCarbon 3.3.2, Apple M4 için 20 W katalog değerini sürecin kullandığı toplam CPU kapasitesi oranıyla çarpar. Bu bellek aralığında RAM modeli 3 W kullanır. Her faz için `start_task` ve `stop_task` çağrılır. Güç izleme aralığı 1 saniyedir. Enerji her fazın kapanışında bir kez hesaplanır. PUE 1’dir. Sonuçlar CPU ve RAM için **tahmini enerji tüketimidir**. İki saniyelik pencerede az sayıda güç örneği alınır. İzleyicinin ek yükü ve güç modelinin varsayımları özellikle kısa çağrıların tahminini etkiler. GPU eğitimde veya tahminde kullanılmaz. [CodeCarbon yöntemi](https://docs.codecarbon.io/latest/explanation/methodology/) · [Sürüm 3.3.2 donanım kataloğu](https://github.com/mlco2/codecarbon/blob/v3.3.2/codecarbon/data/hardware/cpu_power.csv)

**Bellek.** psutil her 5 ms’de Python sürecinin fiziksel bellekte tuttuğu alanı (RSS) örnekler. Başlangıç ve gözlenen tepe ayrı kaydedilir. Mutlak tepe Python’u, kütüphaneleri, bellekteki veriyi ve ilgili fazın çalışma alanını içerir. İki örnekleme anı arasındaki çok kısa artışlar kaçabilir. Çalıştırıcı, ölçümü bilinen 32 MiB büyüklüğünde bir bellek tahsisiyle sınar. [RAM kontrolü](results/ram_check.json) · [Donanım ve yazılım sürümleri](results/environment.json)

| Ham CSV sütunu | Birimi veya anlamı |
|---|---|
| `train_seconds`, `inference_seconds` | Bir eğitim veya tüm test kümesi için bir tahmin çağrısının ortalama duvar süresi, saniye |
| `*_cpu_seconds` | Bir çağrıya düşen süreç CPU süresi, saniye |
| `*_baseline_rss_mib`, `*_peak_rss_mib` | Faz başındaki ve faz boyunca gözlenen en yüksek RSS, MiB |
| `*_energy_kwh` | Bir çağrıya düşen tahmini enerji, kWh. Wh’ye çevirmek için 1.000 ile çarpılır |
| `*_batch_calls`, `*_batch_seconds`, `*_batch_energy_kwh` | Penceredeki çağrı sayısı, toplam işlem süresi ve toplam enerji tahmini |
| `*_batch_cpu_energy_kwh`, `*_batch_ram_energy_kwh`, `*_batch_gpu_energy_kwh` | Pencere boyunca CodeCarbon’un bileşenlere atfettiği enerji, kWh |
| `*_tracker_seconds`, `*_tracker_window_seconds` | CodeCarbon görev süresi ve görev başlatma/kapatma çağrılarını da kapsayan dış pencere, saniye |
| `*_ram_power_w`, `*_energy_method` | CodeCarbon’un bildirdiği RAM model gücü (W) ve kullanılan enerji tahmin yöntemi |
| `train_indices_sha256`, `test_indices_sha256` | Aynı örneklerin aynı sırayla kullanıldığını denetleyen indeks özetleri |
| `model_pickle_bytes` | Eğitilmiş modelin ve varsa ölçekleyicisinin sıkıştırılmamış pickle boyutu, bayt |

Yıldızlı sütunların her biri `train_` ve `inference_` önekiyle ayrı kaydedilir. Başarılı koşumdan sonra ham CSV ve özet güncellenir. İşçi veya ölçüm doğrulaması hata verirse çalıştırıcı durur. Çıktı klasöründeki `failures.jsonl` dosyasına UTC zaman damgası, model, tohum, eğitim yüzdesi, koşum türü, hata türü ve mesaj yazılır. Aynı komut aynı ortamda eksik koşumlardan devam eder. Başarılı tekrarlar önceki hata kayıtlarını korur.

`verify`, beklenen her birleşimin bir kez bulunduğunu, eğitim ve testte ortak özellik grubu olmadığını, sabit test kümesini, hata matrisinden hesaplanan metrikleri ve iki fazın ölçümlerini denetler. Enerji kontrolü, bileşenlerin toplamını, çağrı sayısıyla normalizasyonu ve RAM model gücüyle tutarlı süre sınırlarını içerir. Özet dosyasının içeriği de ham satırlardan yeniden hesaplanır.

## 4. Tekrarlar arası istatistikler

[İstatistik özeti](results/summary.csv) her model ve eğitim yüzdesi için geçerli tohum sayısını (`n`), beklenen sayıyı (`expected_n`), grup durumunu ve on metriğin ortalama / örnek standart sapma değerlerini içerir. `_std` sütunları beş tohum için 4’e bölen örnek varyansının kareköküdür. Her tohum istatistiğe bir kez katılır. Tam matriste her grupta `n=5` ve `status=complete` görülür.

`python main.py summary` özeti mevcut ham CSV’den yeniden üretir. Eksik tohumlar, yinelenen veya geçersiz satırlar `issues` sütununda gösterilir. Böyle bir durumda komut tanıları dosyaya yazıp hata koduyla çıkar. Kısmi gruplarda ortalama ve sapma geçerli örneklere dayanır. İkiden az örnek olduğunda sapma alanı boş kalır.

Eski satır bazlı bölmeyle alınan 75 ölçüm, baseline, ortam ve bellek kontrolü [önceki sonuç arşivinde](results/archive/before-group-split/) korunur. Arşiv manifestinde dosya özetleri ve kaynak Git sürümü yer alır. Eski CodeCarbon yöntemiyle iki KNN eğitim kaydı 3 W RAM modelini aşıyordu. Kontrollü testte periyodik enerji hesabı ile kapanış hesabı çakıştığında aynı zaman aralığı iki kez toplandı. Eski koşumlarda zamanlayıcının işlem izi bulunmadığı için bu iki kaydın kesin tetikleyicisi belirlenemedi.

Regresyon testleri için `python -m unittest discover -s tests -v` komutunu kullan.

## 5. Mevcut CSV’lerden rapor grafiklerini üret

```sh
python -m pip install matplotlib==3.11.2
python reporting/plot_results.py --results results --output figures
```

Bu komut altı PNG üretir ve model eğitimi yapmaz. Süre, pik RSS, enerji ve
başarı ölçülerinde özet CSV’yi kullanır. ΔRSS ve pickle boyutu istatistiklerini
ham satırlardan hesaplar. Şekil 5, tam eğitim havuzunda F1 ile eğitim ve tahmin için tahmini enerji, süre ve bellek maliyetini karşılaştırır. Times New Roman sistemde kuruluysa kullanılır.
