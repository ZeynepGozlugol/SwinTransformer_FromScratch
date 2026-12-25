# Swin Transformer From Scratch

Swin Transformer mimarisinin PyTorch ile sıfırdan geliştirilmiş, Caltech101 görüntü sınıflandırması için küçültülmüş bir uygulaması. Hazır Swin modeli veya pretrained ağırlık kullanılmıyor.

## Model

| Parametre | Değer |
|---|---|
| Image size | 128 × 128 |
| Patch size | 4 × 4 |
| Window size | 4 × 4 token |
| Embedding dimension | 48 |
| Depths | 2, 2, 2, 2 |
| Attention heads | 3, 6, 12, 24 |
| MLP ratio | 4 |
| Classes | 101 |
| Trainable parameters | 5,155,151 |

Stage boyutları: 32×32×48 → 16×16×96 → 8×8×192 → 4×4×384. Son stage'de tek pencere bulunduğundan shift devre dışıdır. Model sabit giriş çözünürlüğüne ve pencereye tam bölünebilen feature map'lere göre tasarlanmıştır. Patch embedding sonrası LayerNorm uygulanır. Dropout ve stochastic depth bu sadeleştirilmiş sürüme dahil edilmemiştir.

## macOS / PyCharm kurulumu

Python 3.11 önerilir. PyCharm'da zip'ten çıkarılan `SwinTransformer_FromScratch` klasörünü aç. Terminalde proje klasöründe çalıştığından emin ol.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Eğer `python3` sürümün çok eskiyse Python 3.11 veya 3.12 interpreter seç. PyCharm ayarlarından `.venv/bin/python` interpreter olarak kullanılabilir. Apple Silicon üzerinde CPU fallback için terminalde aşağıdaki değişkeni ayarlayabilirsin; desteklenmeyen bazı MPS işlemleri CPU'ya düşebilir.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -c "import torch; print(torch.__version__); print('MPS:', torch.backends.mps.is_available())"
```

Cihaz otomatik seçilir: MPS, CUDA veya CPU. `--device cpu` ile CPU zorlanabilir. MPS performansı ve bellek tüketimi bilgisayarda test edilmelidir.

## Önce modeli kontrol et

```bash
python -m unittest discover -s tests -v
python smoke_test.py
```

Smoke test rastgele iki görüntü ile her stage'in tensor boyutlarını, forward, loss, backward ve optimizer adımını kontrol eder. Veri seti gerekmez. Çıktı `(2, 101)` ve `Gradients valid: True` olmalıdır.

## Veri seti ve kısa eğitim testi

```bash
python train.py --download --epochs 1 --max-batches 3 --output results/quick_test
```

İlk çalıştırmada torchvision Caltech101 veri setini `data/` klasörüne indirir. İnternet gerekir. İndirme tamamlanmışsa `--download` gerekmez. Eğer otomatik indirme başarısız olursa Caltech'in resmi veri arşivinden `101_ObjectCategories` klasörünü `data/caltech101/101_ObjectCategories/` yoluna çıkart. `BACKGROUND_Google` klasörü orijinal arşivde bulunmalı; torchvision bu kategoriyi sınıflandırma dışı bırakır.

Bu kısa çalışma gerçek performans ölçümü değildir. Sadece üç eğitim ve üç validation batch'i ile eğitim döngüsünü test eder. Ayrı çıktı klasörüne kaydedilir.

Veri seti sınıf bazında yaklaşık %70 train, %15 validation ve %15 test olarak seed=42 ile ayrılır. Yuvarlama nedeniyle oranlar küçük miktarda değişir. Train için flip ve rotation augmentation uygulanır, validation/test için uygulanmaz. Bütün görüntüler RGB'ye dönüştürülür ve 128×128 boyutuna getirilir. Sınıf dengesizliği nedeniyle accuracy ile birlikte macro F1 de raporlanır. Varsayılan CrossEntropyLoss ağırlıksızdır.

## Gerçek eğitim

```bash
python train.py --download --epochs 20 --batch-size 8
```

Varsayılan optimizer AdamW, learning rate 0.0003, weight decay 0.05, cosine learning rate scheduler ve seed 42. Bunlar başlangıç seçimleridir; optimize edilmiş hyperparameter sonuçları değildir. Bellek sorunu olursa `--batch-size 4` veya `--batch-size 2` kullan. Eğitim sıfırdan yapılır; pretrained model yoktur. `results/swin/best_model.pt` en yüksek validation accuracy değerine sahip checkpoint'tir. Aynı çıktı klasörüne tekrar eğitim başlatmak önceki sonuçları değiştirebilir; farklı deneyler için `--output` kullan.

## Değerlendirme ve grafikler

```bash
python evaluate.py
python plot_results.py
python predict.py /path/to/image.jpg
```

Test split yalnızca değerlendirme aşamasında kullanılır. `predict.py` tek bir görüntü için en yüksek beş sınıf skorunu gösterir. Softmax skorları kalibre edilmiş güven değerleri değildir.

## Shifted window karşılaştırması

Aynı veri bölünmesi ve eğitim ayarları ile shift kapatılarak ikinci bir model eğitilebilir.

```bash
python train.py --no-shift --epochs 20 --batch-size 8 --output results/no_shift
python evaluate.py --checkpoint results/no_shift/best_model.pt
python plot_results.py --history results/no_shift/history.csv
```

İki modelin öğrenilebilir parametre sayıları aynıdır. Bu deneyde yalnızca shift ve ona bağlı mask mekanizması değişir. Seed aynı olsa da farklı cihazlarda tam bit düzeyinde aynı eğitim sonucu garanti edilmez.

## Dosyalar

- `config.py`: model ve eğitim ayarları
- `models/patch_embedding.py`: patch partition, projection ve normalization
- `models/window_utils.py`: window partition/reverse, cyclic shift/reverse
- `models/relative_position.py`: relative position bias
- `models/attention_mask.py`: shifted window mask
- `models/window_attention.py`: QKV, multi-head attention ve output projection
- `models/mlp.py`: iki linear layer ve GELU
- `models/swin_block.py`: attention, residual ve MLP'nin birleştirilmesi
- `models/patch_merging.py`: stage geçişleri
- `models/swin_stage.py`: ardışık block'lar
- `models/swin_transformer.py`: bütün mimari, pooling ve classification head
- `dataset.py`: preprocessing, stratified split, DataLoader
- `train.py`: eğitim, validation, checkpoint
- `evaluate.py`: test accuracy, macro precision/recall/F1, sınıf metrikleri ve confusion matrix
- `predict.py`: tek görüntü tahmini
- `plot_results.py`: loss/accuracy grafikleri
- `smoke_test.py` ve `tests/`: mimari ve temel doğrulama

## Çıktılar

Eğitim sonucu `results/swin/` içinde `best_model.pt`, `history.csv`, `config.json`, `splits.json` oluşturulur. Değerlendirme `test_metrics.json`, `class_metrics.csv`, `confusion_matrix.csv`; grafik script'i `loss.png`, `accuracy.png` üretir.

## Experimental Results

Both models were trained from scratch on the Caltech101 dataset for 20 epochs using an Apple Silicon GPU (MPS).

| Metric | Swin Transformer | Without Shifted Window |
|---|---:|---:|
| Training Accuracy | 69.53% | 66.03% |
| Best Validation Accuracy | 46.97% | 45.54% |
| Test Accuracy | 45.66% | 45.02% |
| Macro Precision | 26.66% | 26.45% |
| Macro Recall | 26.93% | 26.24% |
| Macro F1-Score | 25.63% | 24.95% |
| Test Loss | 2.4691 | 2.5304 |
| Trainable Parameters | 5,155,151 | 5,155,151 |

The shifted window mechanism improved test accuracy by approximately 0.64 percentage points without introducing additional trainable parameters. Both models showed signs of overfitting. Further experiments with multiple random seeds are needed to confirm the observed improvement.

### Training Curves

![Accuracy](results/swin/accuracy.png)

![Loss](results/swin/loss.png)

## Reference

Liu et al., Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows, ICCV 2021.

https://arxiv.org/abs/2103.14030
## Kaynak

Liu et al., *Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows*, ICCV 2021. https://arxiv.org/abs/2103.14030

Bu proje orijinal Swin-T boyutlarının birebir yeniden üretimi değil, daha küçük bir eğitim uygulamasıdır.
