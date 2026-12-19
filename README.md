# EuroSAT Land-Use Classification: Fine-Tuned ResNet-18 vs. Handcrafted Features

Classifying Sentinel-2 satellite tiles into 10 land-use classes with a fine-tuned ImageNet ResNet-18 (PyTorch), compared against a handcrafted HOG + HSV-histogram + LBP pipeline with an RBF-SVM (scikit-learn).

Course project for CSCE 5222 Feature Engineering, University of North Texas, Fall 2026.

## Results (held-out TEST set, 450 images)

| Pipeline | Accuracy | Macro-F1 [95% CI] | Worst-class recall |
|---|---|---|---|
| Fine-tuned ResNet-18 (layer4 + new head) | **0.962** | **0.962** [0.942, 0.978] | 0.933 |
| HOG + HSV + LBP → RBF-SVM | 0.769 | 0.768 [0.728, 0.802] | 0.578 |

Paired bootstrap difference in macro-F1: **+0.195** [+0.158, +0.235].

## What the notebook covers

- **Layer-wise probe:** linear probes on frozen ResNet-18 features at four depths (layer3 transfers best, VAL macro-F1 0.947).
- **Fine-tuning ladder:** head only vs. layer4 + head vs. full network. Layer4 + head was best (VAL macro-F1 0.9645); full fine-tuning overfit.
- **Augmentation and resolution studies:** augmentation gave a small, consistent gain; 160 px matched 224 px accuracy with a 43% faster forward pass.
- **Label efficiency:** with 25% of the training data, the CNN (0.938) beat the SVM trained on all of it (0.760).
- **Robustness:** 12 corruptions (noise, blur, brightness, rotation, downscaling, JPEG). The CNN is robust to brightness and rotation but sensitive to noise and blur.
- **Interpretability and errors:** Grad-CAM on layer4, t-SNE of embeddings, and tests of hypotheses about the most confused class pairs.
- **Cost:** per-image latency on GPU and CPU, training time and model size for both pipelines.

## Repository contents

| File | Description |
|---|---|
| `eurosat_resnet18_vs_handcrafted.ipynb` | Full notebook with outputs from the final run |
| `common.py` | Course-provided helper functions (unchanged) |
| `splits.csv` | Fixed stratified 70/15/15 split (seed 5222) |
| `results/` | One CSV per results table |
| `data/eurosat/prepare_log.txt` | Log of the data sampling step |

Images, cached features and model weights are not included.

## Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Download EuroSAT (RGB), for example via `torchvision.datasets.EuroSAT`, and sample 300 images per class into `data/eurosat/images/<class>/` (the course's `prepare_data.py` script did this with seed 5222).
3. Run the notebook top to bottom. The final run used Google Colab with a Tesla T4 GPU (about 20 minutes of timed steps).

## Data

EuroSAT: Helber et al., "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," IEEE JSTARS, 2019. https://github.com/phelber/EuroSAT (MIT license).

## AI use

An AI assistant (Claude) helped draft parts of the code and structure the write-up. All experiments were run by me, and every number comes from the notebook's outputs.
