# 📈 Stock Price Prediction with PyTorch — LSTM, GRU, BiLSTM & Transformer

Amazon (AMZN) hisse senedi kapanış fiyatlarını **4 farklı derin öğrenme modeli** ile tahmin eden, production-grade, uçtan uca bir makine öğrenimi projesi.

---

## 📋 Proje Özeti

Bu proje, finansal zaman serisi tahmininde kullanılan dört farklı sinir ağı mimarisini kapsamlı şekilde karşılaştırır:

| Model | Açıklama |
|:------|:---------|
| **LSTM** | Long Short-Term Memory — uzun vadeli bağımlılıkları yakalayan kapılı RNN |
| **GRU** | Gated Recurrent Unit — LSTM'in sadeleştirilmiş, daha hızlı versiyonu |
| **BiLSTM** | Bidirectional LSTM — sekansı hem ileri hem geri işleyen çift yönlü model |
| **Transformer** | Self-Attention tabanlı modern mimari — paralel işleme, pozisyonel kodlama |

### Temel Özellikler

- 🔄 **Teknik göstergeler**: SMA, EMA, RSI, MACD, Bollinger Bands, volatilite
- 📊 **6 değerlendirme metriği**: MSE, RMSE, MAE, MAPE, R², Directional Accuracy
- ⚡ **Gelişmiş eğitim**: Mini-batch DataLoader, Early Stopping, LR Scheduler, Gradient Clipping
- 📈 **6 profesyonel grafik**: Fiyat+göstergeler, loss eğrisi, tahmin karşılaştırma, residual, lag, hata analizi
- 🧪 **Unit testler**: pytest ile model doğrulama
- 🖥️ **CLI desteği**: argparse ile tüm parametreler komut satırından ayarlanabilir
- 💾 **Checkpoint**: En iyi modeller otomatik kaydedilir
- 🔁 **Reproducibility**: Seed sabitleme ile tekrarlanabilir sonuçlar

---

## 📁 Dizin Yapısı

```text
stock-price-prediction/
├── .gitignore
├── docker-compose.yml                     # 🐳 Docker Compose (API + Dashboard)
├── api/                                   # 🌐 FastAPI REST API
│   ├── __init__.py
│   ├── main.py                            # Endpoints: /health, /models, /predict, /train
│   ├── schemas.py                         # Pydantic request/response modelleri
│   └── Dockerfile
├── dashboard/                             # 📊 Streamlit Dashboard
│   ├── app.py                             # İnteraktif web arayüzü
│   └── Dockerfile
├── scripts/
│   └── train_and_save.py                  # Deploy öncesi eğitim scripti
├── data/                                  # Cache edilmiş veri (CSV)
├── notebooks/
│   └── Stock_Prediction_PyTorch.ipynb     # Etkileşimli notebook
├── src/
│   ├── __init__.py
│   ├── config.py                          # Merkezi konfigürasyon
│   ├── data_loader.py                     # Veri çekme, normalizasyon, DataLoader
│   ├── feature_engineering.py             # Teknik göstergeler
│   ├── models.py                          # 4 model: LSTM, GRU, BiLSTM, Transformer
│   ├── train_and_evaluate.py              # Eğitim + değerlendirme + CLI
│   ├── utils.py                           # Seed, logging, EarlyStopping, checkpoint
│   └── visualize.py                       # 6 grafik fonksiyonu
├── results/                               # Üretilen grafikler
├── checkpoints/                           # Model checkpoint dosyaları (.pt)
├── tests/
│   └── test_models.py                     # Unit testler (pytest)
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum ve Çalıştırma

### Ön Koşullar
- Python 3.10+
- pip

### 1. Proje dizinine gidin
```bash
cd stock-price-prediction
```

### 2. Sanal ortam oluşturun (önerilir)
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows
```

### 3. Bağımlılıkları yükleyin
```bash
pip install -r requirements.txt
```

### 4. Çalıştırma

#### Tüm modelleri varsayılan ayarlarla eğitin:
```bash
cd src
python train_and_evaluate.py
```

#### Belirli modelleri seçerek çalıştırın:
```bash
python train_and_evaluate.py --models lstm gru
```

#### Tüm parametreleri özelleştirin:
```bash
python train_and_evaluate.py \
    --ticker AMZN \
    --epochs 200 \
    --batch-size 128 \
    --lr 0.0005 \
    --hidden-dim 64 \
    --num-layers 3 \
    --dropout 0.3 \
    --patience 20 \
    --lookback 30 \
    --models lstm gru bilstm transformer
```

#### Sadece Close fiyatı ile (teknik göstergesiz):
```bash
python train_and_evaluate.py --no-features --models lstm gru
```

#### Farklı hisse senedi:
```bash
python train_and_evaluate.py --ticker AAPL --period 5y
```

### 5. Jupyter Notebook ile çalıştırma
```bash
jupyter notebook notebooks/Stock_Prediction_PyTorch.ipynb
```

### 6. Unit testleri çalıştırma
```bash
python -m pytest tests/ -v
```

---

## ⚙️ Hiper-parametreler

| Parametre | Varsayılan | CLI Flag | Açıklama |
|:----------|:-----------|:---------|:---------|
| Ticker | AMZN | `--ticker` | Hisse senedi sembolü |
| Period | 10y | `--period` | Geçmiş veri aralığı |
| Lookback | 20 | `--lookback` | Sliding window pencere boyutu |
| Train/Val/Test | 70/15/15 | — | Veri bölme oranları |
| Batch Size | 64 | `--batch-size` | Mini-batch boyutu |
| Hidden Dim | 32 | `--hidden-dim` | RNN gizli boyutu |
| Num Layers | 2 | `--num-layers` | Katman sayısı |
| Dropout | 0.2 | `--dropout` | Dropout oranı |
| Epochs | 100 | `--epochs` | Maksimum epoch |
| Learning Rate | 0.001 | `--lr` | Başlangıç öğrenme oranı |
| Patience | 15 | `--patience` | Early stopping sabır değeri |
| Grad Clip | 1.0 | `--max-grad-norm` | Gradient clipping eşiği |
| Seed | 42 | `--seed` | Random seed |

---

## 📊 LSTM vs GRU vs BiLSTM vs Transformer Karşılaştırma

> **Not:** Aşağıdaki değerler örnek çalıştırma sonuçlarıdır. Gerçek değerler veri ve donanıma göre değişir.

| Metrik | LSTM | GRU | BiLSTM | Transformer |
|:-------|:-----|:----|:-------|:------------|
| **Parametre Sayısı** | ~9K | ~7K | ~17K | ~22K |
| **Eğitim Süresi (s)** | ~15–25 | ~12–20 | ~20–35 | ~25–40 |
| **Test MSE** | — | — | — | — |
| **Test RMSE** | — | — | — | — |
| **Test MAE** | — | — | — | — |
| **Test MAPE (%)** | — | — | — | — |
| **Test R²** | — | — | — | — |
| **Directional Acc (%)** | — | — | — | — |

> Güncel sonuçlar için `python src/train_and_evaluate.py` çalıştırın — tablo konsola yazdırılır.

---

## 🔧 Teknik Göstergeler

Proje, `feature_engineering.py` modülü ile aşağıdaki göstergeleri otomatik hesaplar:

| Gösterge | Formül | Pencere |
|:---------|:-------|:--------|
| **SMA** | $\text{SMA}_n = \frac{1}{n}\sum_{i=0}^{n-1} p_{t-i}$ | 7, 21 gün |
| **EMA** | $\text{EMA}_t = \alpha \cdot p_t + (1-\alpha) \cdot \text{EMA}_{t-1}$ | 14 gün |
| **RSI** | $\text{RSI} = 100 - \frac{100}{1 + RS}$ | 14 gün |
| **MACD** | $\text{MACD} = \text{EMA}_{12} - \text{EMA}_{26}$ | 12/26/9 |
| **Bollinger** | $\text{Upper/Lower} = \text{SMA}_{20} \pm 2\sigma$ | 20 gün |
| **Volatilite** | Rolling Std(returns) | 20 gün |
| **Returns** | Günlük % değişim + log return | — |

---

## 📈 Üretilen Grafikler

Pipeline çalıştırıldığında `results/` dizininde 6 grafik otomatik üretilir:

| Grafik | Dosya | Açıklama |
|:-------|:------|:---------|
| Fiyat + Göstergeler | `price_with_indicators.png` | Kapanış fiyatı, SMA'lar ve Bollinger Bantları |
| Eğitim Loss | `training_loss.png` | 4 modelin train/val loss eğrileri (log scale) |
| Tahmin Karşılaştırma | `actual_vs_predicted.png` | Gerçek vs. 4 model tahmini |
| Residual Analizi | `residual_analysis.png` | Hata dağılımı (scatter + histogram) |
| Lag Analizi | `lag_analysis.png` | Tahmin hatalarının otokorelasyonu |
| Hata Zaman Serisi | `prediction_error.png` | Mutlak hata + kümülatif hata |

---

## 🏗️ Mimari Diyagram

```mermaid
graph LR
    A["yfinance<br/>(AMZN 10y)"] --> B["Feature<br/>Engineering"]
    B --> C["MinMaxScaler<br/>(-1, 1)"]
    C --> D["Sliding Window<br/>(lookback=20)"]
    D --> E["Train/Val/Test<br/>(70/15/15)"]
    E --> F["DataLoader<br/>(batch=64)"]
    
    F --> G["LSTM"]
    F --> H["GRU"]
    F --> I["BiLSTM"]
    F --> J["Transformer"]
    
    G --> K["Evaluation<br/>(6 Metrics)"]
    H --> K
    I --> K
    J --> K
    
    K --> L["6 Grafik<br/>+ Checkpoint"]
```

---

## ⚠️ Limitations & Critical Reflection

### 🔄 Gecikme Etkisi (Lag Effect)

LSTM, GRU ve benzeri tekrarlayan modeller, finansal zaman serisi tahminlerinde karakteristik bir **gecikme etkisi** sergiler. Model çıktıları, gerçek fiyat hareketini yaklaşık **1 gün gecikmeyle taklit eder**. Bu, modelin "tahmin" yapmaktan ziyade "gecikmeli kopyalama" yaptığı anlamına gelir.

**Düşük MSE/RMSE değerleri yanıltıcıdır** — model, fiyatın otokorelasyonundan yararlanarak matematiksel olarak düşük hata elde eder, ancak gerçek prediktif değeri sınırlıdır.

### 📉 Finansal Piyasalarda Gürültü ve Öngörülemezlik

Finansal piyasalar **yarı-rastgele (semi-stochastic)** yapıdadır. Fiyatı etkileyen faktörler:

- **Makroekonomik göstergeler**: Faiz kararları, enflasyon, işsizlik
- **Jeopolitik olaylar**: Savaşlar, ticaret savaşları, pandemi
- **Şirket haberleri**: Kazanç raporları, yönetim değişiklikleri
- **Piyasa psikolojisi**: FOMO, panik satışı, spekülatif balonlar
- **Algoritmik trading**: HFT botları, hedge fonları

Bu dışsal faktörlerin hiçbiri salt fiyat verisinden öğrenilemez.

### 📐 Etkin Piyasa Hipotezi (EMH)

**Efficient Market Hypothesis** teorisine göre, mevcut tüm kamuya açık bilgiler zaten fiyata yansımıştır. Dolayısıyla geçmiş fiyat hareketlerinden gelecekteki fiyatları sistematik olarak tahmin etmek teorik olarak mümkün değildir.

### 🎯 Directional Accuracy Meselesi

Gerçek bir trading sistemi için önemli olan metrik MSE/RMSE değil, **yön tahmini doğruluğudur** (Directional Accuracy). %50'nin üzerinde tutarlı bir DA elde etmek bile son derece zordur.

### 🔬 İyileştirme Önerileri

Prodüksiyon düzeyinde bir sistem için:

| İyileştirme | Açıklama |
|:------------|:---------|
| **Çoklu veri kaynağı** | Volume, OHLC, sektörel endeksler, makro veriler |
| **Sentiment analizi** | Haber/sosyal medya NLP analizi |
| **Ensemble** | Birden fazla modelin ağırlıklı ortalaması |
| **Walk-forward validation** | Gerçekçi zaman serisi cross-validation |
| **Risk metrikleri** | Sharpe ratio, maximum drawdown, VaR |
| **Attention mekanizması** | Temporal attention ile önemli zaman adımlarına odaklanma |
| **Multi-horizon** | Tek gün yerine çoklu zaman ufku tahmini |

> ⚠️ **Bu proje eğitim amaçlıdır.** Gerçek finansal yatırım kararları için kullanılmamalıdır.

---

## 🌐 Deployment (Canlıya Alma)

### Mimari

```mermaid
graph TB
    U["🖥️ Kullanıcı"] --> S["Streamlit Dashboard<br/>localhost:8501"]
    S --> A["FastAPI Backend<br/>localhost:8000"]
    A --> M["Checkpoint<br/>(Eğitilmiş Modeller)"]
    A --> Y["yfinance<br/>(Canlı Veri)"]
    D["🐳 Docker Compose"] --> S
    D --> A
```

### Yol 1: Lokal Çalıştırma

```bash
# 1. Modelleri eğit
cd src && python train_and_evaluate.py && cd ..

# 2. API başlat (Terminal 1)
cd api && uvicorn main:app --port 8000 --reload

# 3. Dashboard başlat (Terminal 2)
streamlit run dashboard/app.py
```
→ Tarayıcıda `http://localhost:8501` açılır

### Yol 2: Docker ile

```bash
# Önce modelleri eğitin (checkpoint oluşması lazım)
cd src && python train_and_evaluate.py && cd ..

# Docker ile her iki servisi başlatın
docker-compose up --build
```
→ Dashboard: `http://localhost:8501`
→ API: `http://localhost:8000/docs` (Swagger UI)

### Yol 3: Bulut Deploy

```bash
# Railway / Render / Fly.io
docker build -t stock-predictor .
docker push <registry>/stock-predictor
```

### API Kullanımı

```bash
# Sağlık kontrolü
curl http://localhost:8000/health

# Mevcut modeller
curl http://localhost:8000/models

# Tahmin al
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AMZN", "model": "lstm"}'

# Model eğit (uzun sürebilir)
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AMZN", "model": "gru", "epochs": 50}'
```

---

## 📄 Lisans

Bu proje eğitim ve araştırma amaçlıdır. MIT Lisansı altında serbestçe kullanılabilir.
