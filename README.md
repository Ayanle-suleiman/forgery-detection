# Image Forgery and Tampering Detection Using CNNs

FYP Project 117 · Supervisor: Amirul Azuani Romie · Data Science track
Prototype by Ayanle Suleiman Jama

## Problem statement

Photo editing tools make it easy to copy-move part of an image, splice in objects from another photo, or remove things. The results often look completely real. Forged images are used for fake news, fraud and fake evidence, and ordinary users have no quick way to check a photo. Existing deep learning detectors often score highly on one dataset but fail on photos from other sources, and most only say "fake" without showing where the edit is.

This project builds a CNN-based tool that (1) extracts forensic clues (ELA, noise, edges), (2) classifies an image as authentic or tampered with a confidence score, and (3) highlights the suspicious region, all in a simple upload-and-check web app.

## How the code maps to the objectives

| Objective | Files |
|---|---|
| 1. Identify visual features of forgery (preprocessing) | `src/features.py`: ELA, noise residual (SRM filter), edge map |
| 2. Train a CNN to classify real vs forged | `src/model.py`, `src/data.py`, `src/train.py`, `src/evaluate.py`, `src/metrics.py` |
| 3. Prototype with real-time detection and tampered-region visualisation | `app.py` (Streamlit), `src/gradcam.py`, `src/inference.py` |
| Extra: data for all 3 forgery types | `src/synth.py` generates copy-move, splicing and removal with masks |

## Setup

Use **Python 3.9 – 3.12**.

```bash
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**Intel Mac:** PyTorch's last Intel-Mac version is 2.2.2, and it needs Python ≤ 3.12 and NumPy 1.x. `requirements.txt` picks these versions automatically, but you must create the venv with Python 3.12, not 3.13/3.14:

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The app works immediately. A small demo model is included in `runs/demo_pipeline_test/`. It was trained only on a tiny synthetic set to test the pipeline. It is **NOT** accurate on real photos. Train a real model as described below.

You can also check images from the command line:

```bash
python src/inference.py --ckpt runs/demo_pipeline_test/best.pt sample_images/*.jpg
```

## Train the real model (use Google Colab with a free GPU)

Open `notebooks/train_colab.ipynb` in Colab (Runtime → Change runtime type → GPU). It does the same as these commands:

```bash
# 1. Get CASIA v2 from Kaggle (search "CASIA 2.0 image tampering detection dataset")
#    It has folders Au/ (authentic) and Tp/ (tampered).
python src/prepare_casia.py --au CASIA2/Au --tp CASIA2/Tp --out data/casia2

# 2. Baseline: small CNN trained from scratch
python src/train.py --data data/casia2 --arch simple_cnn --mode ela --epochs 20 --name baseline_cnn

# 3. Main model: pretrained EfficientNet-B0 (transfer learning)
python src/train.py --data data/casia2 --arch efficientnet_b0 --mode ela --epochs 12 --name effnet_ela

# 4. Try the noise-residual input too, and compare
python src/train.py --data data/casia2 --arch efficientnet_b0 --mode noise --epochs 12 --name effnet_noise

# 5. Cross-dataset test (your key experiment): test on data the model never saw
python src/synth.py --src some_folder_of_real_photos --out data/synthetic --n 1500
python src/evaluate.py --ckpt runs/effnet_ela/best.pt --data data/casia2 data/synthetic
```

Download `runs/<name>/best.pt` from Colab into the same `runs/<name>/` folder locally, and it appears in the app's model dropdown.

Each training run saves `best.pt`, `metrics.json`, `history.png` (loss and validation curves) and `confusion_val.png`, ready for your report. It also saves `history.csv`, `history.json` and `last.pt`.

`evaluate.py` writes to `runs/<name>/eval/`: one JSON file, confusion matrix and prediction CSV per dataset, plus `roc.png` and `summary.csv`. For synthetic data it also reports how many copy-move, splicing and removal images were caught.

Useful extra options (all scripts have `--help`):

| Script | Option | What it does |
|---|---|---|
| `train.py` | `--mode ela / noise / rgb` | network input |
| `train.py` | `--arch simple_cnn / resnet18 / efficientnet_b0` | model |
| `train.py` | `--crop 256` | training crop size (no resizing) |
| `train.py` | `--jpeg-prob 0.5` | chance of random JPEG re-compression (0 = off) |
| `train.py` | `--patience 5` | early stopping after N epochs without AUC gain |
| `train.py` | `--max-train N --max-val N` | quick test on a few images |
| `synth.py` | `--splits 0.7,0.15,0.15` | make train/val/test folders (extra training data) |
| `synth.py` | `--types copy_move,splicing,removal` | which forgeries to make |
| `prepare_casia.py` | `--link` | symlinks instead of copies (saves disk space) |
| `evaluate.py` | `--threshold 0.5` | override the threshold chosen on validation data |

## Three design decisions (explain these in your report and viva)

1. **No resizing.** ELA and noise traces are pixel-level details, and resizing blurs them away. Training uses random crops at native resolution, and the app analyses the full image. The ELA/noise feature is computed on the whole image *before* cropping, because JPEG works on an 8×8 grid that cropping would shift. In our tests, resizing made the model unable to learn at all.
2. **Random JPEG re-compression during training** (`RandomJPEG` in `src/data.py`). CASIA v2's authentic and tampered images differ in compression, so a CNN can "cheat" by learning that instead of real tampering. Re-compressing randomly removes that shortcut.
3. **Best model chosen by AUC, not F1.** F1 rewards a useless model that labels everything "tampered". AUC can't be gamed that way. After choosing the best epoch, the decision threshold is set on the validation set (Youden's J: best recall + specificity) and saved in `best.pt`; the app uses it as the default.

The baseline CNN uses average + max pooling, because a forgery is a small local patch: average pooling alone dilutes it, and in our tests that version couldn't even memorise 80 training images. All three models use the same average + max pooling head, so they can be compared fairly, and it lets them run on images of any size.

Two more things that make the results trustworthy:

* **No leakage in the CASIA split.** CASIA tampered files are named after the authentic photos they were made from (e.g. `Tp_D_CNN_M_N_ani00057_ani00055_11149.jpg` uses `Au_ani_00057` and `Au_ani_00055`). `prepare_casia.py` keeps all images that share a source photo in the same split, so the test set never contains a photo the model saw in training.
* **Class balance.** CASIA v2 has more authentic than tampered images; the loss uses `pos_weight` to balance them.

## Datasets

| Dataset | Forgery types | Use |
|---|---|---|
| CASIA v2 (Kaggle) | splicing, copy-move | main training set |
| Columbia Uncompressed Splicing | splicing | cross-dataset test |
| CoMoFoD | copy-move | cross-dataset test |
| DEFACTO (inpainting subset) | removal | removal test |
| `src/synth.py` output | all three, with masks | extra training and testing data |

To test on Columbia, CoMoFoD or DEFACTO, put their images into `<folder>/authentic/` and `<folder>/tampered/` and pass the folder to `evaluate.py --data`.

Note: the original CASIA v2 ground-truth masks are unreliable. If you add segmentation later, use the community-corrected masks.

## Limitations

* Grad-CAM shows where the model looked, not a pixel-perfect outline of the edit. A U-Net segmentation model is the optional next step (the masks from `synth.py` can be used to train it).
* Heavy re-compression, resizing, screenshots and social-media uploads can erase traces.
* AI-generated images are out of scope (confirm with your supervisor).
* Very large photos (over about 2.5 megapixels) are analysed in overlapping 1024×1024 tiles; the image score is the highest tile score.

## Project structure

```
app.py                       Streamlit prototype
requirements.txt
src/features.py              ELA, noise residual, edges
src/synth.py                 synthetic copy-move / splicing / removal generator (+ masks)
src/prepare_casia.py         split CASIA v2 into train/val/test (no leakage)
src/data.py                  dataset + augmentation (random crop, random JPEG)
src/model.py                 simple CNN, ResNet-18, EfficientNet-B0
src/train.py                 training with early stopping, AUC model selection
src/evaluate.py              test-set and cross-dataset evaluation
src/metrics.py               metrics and plots (confusion matrix, curves, ROC)
src/gradcam.py               Grad-CAM heatmap + suspicious-region box
src/inference.py             load a model and analyse one image (used by the app)
notebooks/train_colab.ipynb  step-by-step training on Colab GPU
sample_images/               examples for the app
runs/demo_pipeline_test/     tiny demo model (pipeline test only)
```
