# YZL-405 Part 2 — Yapay Zekâ ile Yazılım Hata Tahmini

Bu depo, NASA/PROMISE JM1 veri kümesinde yazılım modüllerinin hata içerip içermediğini tahmin etmek için dört makine öğrenmesi modelini karşılaştırır: Logistic Regression, Decision Tree, Random Forest ve SVM.

## Dosyalar
- `train_models.py`: deneyi baştan sona çalıştırır.
- `sdp/data.py`, `sdp/models.py`, `sdp/evaluate.py`: veri yükleme, ön işleme ve modeller, ölçüt ve grafikler.
- `data/jm1.arff`: bu deneyde kullanılan JM1 ARFF dosyası.
- `requirements.txt`: Python bağımlılıkları.
- `outputs/`: test metrikleri, grafikler ve deney bilgisi.

## Kurulum ve çalıştırma
Python 3.10–3.13 önerilir.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_models.py --data data/jm1.arff --target label
```

Komut depo ana dizininde çalıştırılmalıdır. CSV dosyası da `--data` ile verilebilir. Hedef sütun varsayılan olarak `label` dahil yaygın adlardan otomatik bulunur.

## Deney ve veri sızıntısını önleme
Veri önce stratified biçimde eğitim/test kümelerine ayrılır. Eksik değer doldurma, kategorik değişken kodlama, ölçekleme ve sabit/boş özelliklerin elenmesi tek bir scikit-learn Pipeline içinde bulunur. `VarianceThreshold` dahil tüm öğrenilen ön işleme adımları yalnızca eğitim verisine fit edilir; test verisi bu adımları öğrenmekte kullanılmaz. Bu nedenle test kümesinden bilgi sızıntısı önlenir. Hedef değeri eksik satırlar modellemeden önce çıkarılır; `label` değerleri N=0 ve Y=1 olarak kodlanır.

## Çıktılar
Çalıştırma sonunda `outputs/` altında `model_results.csv`, `confusion_matrices.png`, `metric_comparison.png` ve `experiment_info.json` üretilir. CSV'deki metrikler ayrılmış test kümesine aittir. JM1'in farklı kopyalarında satır sayısı değişebileceğinden raporda kullanılan dosya ve deney bilgisi belirtilmelidir.

## Sınırlılıklar
Bu sürüm tek bir stratified hold-out ayrımıyla temel model karşılaştırması yapar; çapraz doğrulama ve hiperparametre optimizasyonu içermez. Accuracy, sınıf dengesizliği nedeniyle tek başına yorumlanmamalı; özellikle Recall, F1-score ve ROC-AUC birlikte değerlendirilmelidir.
