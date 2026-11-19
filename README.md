# CSE303 · MAGIC Telescope sınıflandırma deneyi

Bu deney, aynı teleskop olaylarını sınıflandırırken Logistic Regression, KNN ve Random Forest’ın eğitim süresi, tahmin süresi, bellek kullanımı, tahmini enerji tüketimi ve başarısının eğitim kümesi büyüdükçe nasıl değiştiğini ölçer.

## 1. Ortamı kur ve veriyi incele

Python 3.13 ile proje klasöründe çalış. Aşağıdaki komutlar macOS ve Linux içindir. İlk kurulum ve veri indirme internet bağlantısı gerektirir.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py prepare
```

Bu bilgisayarda `.venv` hazır. Yeni bir terminal açtığında `source .venv/bin/activate` ile onu etkinleştirebilirsin.

**İlk kontrol.** [Veri profilinde](results/dataset_profile.json) 19.020 kayıt, 10 sayısal özellik, 12.332 gama olayı (`g`), 6.688 hadron olayı (`h`) ve sıfır eksik değer görmelisin. Veri, Monte Carlo benzetimiyle üretilmiş teleskop olaylarından oluşur. Model, her olayın sayısal görüntü özelliklerinden gama sinyali olup olmadığını tahmin eder. OpenML dosyasındaki `class:` hedef sütunudur. Kayıt kimliği `ID` girdilerden çıkarılır. İndirme sırasında sabitlenen MD5 özeti kontrol edilir. [OpenML veri seti 1120, sürüm 1](https://www.openml.org/d/1120) · [UCI veri açıklaması](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope)

Her tekrar sınıf oranını koruyan bir %80 eğitim / %20 test bölmesiyle başlar. Tohumlar 42, 43, 44, 45 ve 46’dır. Aynı tohumda üç model ve beş eğitim büyüklüğü **aynı 3.804 test olayını** kullanır. Bir sonraki tohumda yeni bir bölme oluşturulur. Her sınıftan seçilen eğitim örnekleri iç içedir, dolayısıyla küçük kümedeki her olay büyük kümede de bulunur.

| Eğitim havuzunun yüzdesi | Eğitim olayı | Test olayı |
|---:|---:|---:|
| %20 | 3.043 | 3.804 |
| %40 | 6.086 | 3.804 |
| %60 | 9.130 | 3.804 |
| %80 | 12.173 | 3.804 |
| %100 | 15.216 | 3.804 |

## 2. Üç modeli aynı veride çalıştır

```sh
python main.py baseline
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

```sh
python main.py run
python main.py verify
```

Her tohumda üç model beş eğitim büyüklüğünde çalışır. Koşum sırası sabit bir tohumla karıştırılır. Her koşum ayrı bir Python sürecinde, aynı bilgisayarda, CPU üzerinde ve model başına tek hesaplama iş parçacığıyla yürür. [Ham sonuçlarda](results/raw_results.csv) her satır bir model, bir eğitim yüzdesi ve bir tohuma karşılık gelir. Aşama 2’deki üç ön koşum bu 75 satıra dahil edilmez.

**Süre ve enerji.** Eğitim ve tahmin ayrı CodeCarbon oturumları kullanır. İki saniyeden kısa işler aynı ölçüm penceresinde tekrarlanır. Her eğitim çağrısı yeni bir model kurar. Her tahmin çağrısı aynı eğitilmiş modeli ve aynı test kümesini kullanır. Toplam süre ve enerji tamamlanan çağrı sayısına bölünür. Her konfigürasyon için beş deney tekrarı, beş ayrı bölme tohumuna karşılık gelir. Pencere içi çağrılar tek satırda birleştirilir. Farklı tohumların test kümeleri kısmen örtüşebilir. Beş satır arasındaki değişkenlik hem veri bölmesinin etkisini hem de ölçüm dalgalanmasını içerir. Metrik hesaplama, veri indirme ve modelin boyutunu ölçme zaman pencerelerinin dışındadır.

Bu makinede CodeCarbon 3.3.2, Apple M4 için 20 W katalog değerini sürecin kullandığı toplam CPU kapasitesi oranıyla çarpar. RAM bileşeni, bu bellek aralığında yaklaşık 3 W alan bir modele dayanır. Ölçüm aralığı 1 saniye, PUE 1’dir. Dolayısıyla sonuçlar CPU ve RAM için **tahmini enerji tüketimidir**. Kısa pencerelerde izleyicinin ek yükü ve güç modelinin varsayımları önemlidir. GPU eğitimde veya tahminde kullanılmaz. [CodeCarbon yöntemi](https://docs.codecarbon.io/latest/explanation/methodology/) · [Sürüm 3.3.2 donanım kataloğu](https://github.com/mlco2/codecarbon/blob/v3.3.2/codecarbon/data/hardware/cpu_power.csv)

**Bellek.** psutil her 5 ms’de Python sürecinin fiziksel bellekte tuttuğu alanı (RSS) örnekler. Başlangıç ve gözlenen tepe ayrı kaydedilir. Mutlak tepe Python’u, kütüphaneleri, bellekteki veriyi ve ilgili fazın çalışma alanını içerir. İki örnekleme anı arasındaki çok kısa artışlar kaçabilir. Çalıştırıcı, ölçümü bilinen 32 MiB büyüklüğünde bir bellek tahsisiyle sınar. [RAM kontrolü](results/ram_check.json) · [Donanım ve yazılım sürümleri](results/environment.json)

| Ham CSV sütunu | Birimi veya anlamı |
|---|---|
| `train_seconds`, `inference_seconds` | Bir eğitim veya tüm test kümesi için bir tahmin çağrısının ortalama duvar süresi, saniye |
| `*_cpu_seconds` | Bir çağrıya düşen süreç CPU süresi, saniye |
| `*_baseline_rss_mib`, `*_peak_rss_mib` | Faz başındaki ve faz boyunca gözlenen en yüksek RSS, MiB |
| `*_energy_kwh` | Bir çağrıya düşen tahmini enerji, kWh. Wh’ye çevirmek için 1.000 ile çarpılır |
| `*_batch_calls`, `*_batch_seconds`, `*_batch_energy_kwh` | Penceredeki çağrı sayısı, toplam işlem süresi ve toplam enerji tahmini |
| `*_batch_cpu_energy_kwh`, `*_batch_ram_energy_kwh`, `*_batch_gpu_energy_kwh` | Pencere boyunca CodeCarbon’un bileşenlere atfettiği enerji, kWh |
| `*_tracker_seconds`, `*_energy_method` | İzleyicinin açık kaldığı süre ve kullanılan yöntem |
| `train_indices_sha256`, `test_indices_sha256` | Aynı örneklerin aynı sırayla kullanıldığını denetleyen indeks özetleri |
| `model_pickle_bytes` | Eğitilmiş modelin ve varsa ölçekleyicisinin sıkıştırılmamış pickle boyutu, bayt |

Yıldızlı sütunların her biri `train_` ve `inference_` önekiyle ayrı kaydedilir. Sonuçlar her koşumdan sonra diske yazılır. Kesinti olursa aynı komut aynı ortamda eksik satırlardan devam eder. `verify`, tüm birleşimlerin birer kez bulunduğunu, veri bölmelerini, hata matrisinden hesaplanan metrikleri ve faz ölçümlerini denetler. Mevcut sonuçları koruyarak yeni ölçümler almak için iki komutta da yeni bir klasör belirt.

```sh
python main.py run --output results/tekrar
python main.py verify --output results/tekrar
```
