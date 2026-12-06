# Correct Prediction, Wrong Evidence: Auditing Shortcut Reliance in Image Classifiers

CS 6501 Trustworthy Machine Learning, final project
Anissa Patel and Manvitha Sunkireddy

## Overview

An image classifier can reach high accuracy by relying on a spurious feature, such as the background, instead of the object it is meant to recognize. Accuracy alone cannot reveal this. This project asks whether such cases can be detected one prediction at a time: given a correct prediction, did the model use the object or the background?

We built an auditor that assigns each correct prediction a risk score for relying on the background. It combines two signals: where the model looked, measured with Grad-CAM, and how much the model's confidence drops when the background is replaced. It was evaluated against an independent ground truth on a synthetic dataset with a planted shortcut and on the Waterbirds benchmark.

Main finding: attribution maps alone are not sufficient evidence that a correct prediction is trustworthy. Combining Grad-CAM with a small number of background swaps gave the best results on Waterbirds (AUROC 0.944, compared with 0.919 for swaps alone and 0.866 for Grad-CAM alone, better in all 3 seeds). On the synthetic data the swaps alone were already close to perfect, so the combined score matched them. Model confidence was close to useless for this task on both datasets.

## Project breakdown

The project has eight parts. Each one maps to specific files in the repository.

1. Synthetic dataset. 14,000 images of size 64x64, each showing a circle, square or triangle on a striped, dotted or checkered grayscale background. In the training split each shape appears on its matching texture 90% of the time, which creates the shortcut. Every image is defined by one row in a frozen manifest and rendered on demand, so the data is exactly reproducible. Files: scripts/make\_manifest.py, src/render\_images.py, data/manifest/.
2. Biased and control models. A small CNN (four convolutional blocks, about 240,000 parameters) is trained on the synthetic data in two versions. The biased model sees the 90% shape and background pairing. The control model sees the same shapes with randomly assigned backgrounds, so it cannot benefit from the shortcut; it serves as a negative control. Each is trained with 3 seeds in deterministic mode. File: src/train\_pilot.py.
3. Ground truth (shortcut criterion). For each correct prediction, the object is kept pixel-identical and the background is replaced 14 times. The prediction is labelled shortcut-reliant if any replacement changes the predicted class or lowers the probability of the true class by more than 0.5. File: src/shortcut\_criterion.py.
4. The auditor (proposed method). Two features are computed for each correct prediction. The first is Grad-CAM localization: the share of the Grad-CAM map that falls on the object, adjusted for object size so that large objects do not score well by chance. The second is swap sensitivity: the average drop in confidence over 2 background replacements, which are different from the 14 used by the ground truth. A logistic regression, fitted on the development split, combines the two features into a single risk score. Files: src/grad\_cam\_auditor.py, src/final\_eval.py.
5. Additional attribution methods. Integrated Gradients (with black, gray and blurred baselines) and Saliency are scored in the same way as Grad-CAM, so the methods can be compared directly. Object masks are also enlarged by 1 and 2 pixels to check that results do not depend on mask edges. Files: src/attribution\_methods.py, src/attribution\_scores.py.
6. Evaluation. Every score (the auditor, each attribution method, swaps alone, confidence alone, and several ablations) is fitted on the development split and reported on the held-out test split. The evaluation protocol was committed to the repository before any test audit was run. We report AUROC, average precision and F1, the share of control-model predictions that are flagged, bootstrap confidence intervals, and paired bootstrap tests between methods, as mean and standard deviation over 3 seeds. Files: src/final\_eval.py, src/aggregate\_results.py, configs/final\_protocol.json.
7. Waterbirds validation. The same audit is repeated on real photographs of land and water birds, using ImageNet-pretrained ResNet-50 models (biased and control, 3 seeds). This required rebuilding the dataset with its bird masks, producing background swaps by removing the bird from donor images and pasting the audited bird onto them, and building a control training set with randomized backgrounds. Files: src/waterbirds\_hf.py, src/waterbirds\_data.py, src/waterbirds\_train.py, src/waterbirds\_audit.py, src/waterbirds\_eval.py.
8. Further analyses. A shortcut-strength experiment (biased models trained at 60%, 75% and 97% background match), a failure gallery of individual cases, a check of object size by class, and a compute summary. These run in the final synthetic notebook.

## Repository layout

\## Repository layout



```

data/manifest/     frozen synthetic split: manifest.csv and manifest\_summary.json

data/first\_start/  outputs of the week-1 feasibility pilot

scripts/           manifest builder, week-1 pilot, week-4 attribution comparison, run timer

src/               project code (see the breakdown above)

notebooks/         TML\_CPWE\_final.ipynb (synthetic study), TML\_CPWE\_waterbirds.ipynb (Waterbirds study)

configs/           final\_protocol.json and week-3 settings

checkpoints/       checkpoint fingerprints and the small synthetic models (checkpoints/synthetic/)

results/           final\_synthetic/ and waterbirds/ hold the final results (CSV and figures);

&#x20;                  models\_final/ holds training summaries of the final models; audit\_dev/,

&#x20;                  week3/ and attribution\_comparison/ are earlier milestone results

requirements.txt   Python dependencies

```



The Beyond Accuracy reference code was read for background only and is not included.

## Setup

Python 3.10 or later. A GPU is recommended for Waterbirds; the synthetic study also runs on CPU, more slowly.

```bash
git clone https://github.com/MSunki/shortcut-audit.git
cd shortcut-audit
python -m venv .venv
source .venv/bin/activate      
pip install -r requirements.txt
```

All final models were trained deterministically. Set the following before training:

```bash
export CUBLAS\\\_WORKSPACE\\\_CONFIG=:4096:8      
```

## Data

### Synthetic data

No download is required for this, Images are rendered from data/manifest/manifest.csv. Each image has its own random seed, and the seed ranges of the splits do not overlap.

|Split|Images|Shape and background match|Seeds|
|-|-|-|-|
|Train|10,000|90%|from 100000|
|Development|2,000|60%|from 200000|
|Test, aligned|1,000|90%|from 300000|
|Test, reversed|1,000|0%|from 310000|

To confirm the manifest is unchanged, rebuild it and compare fingerprints. The SHA-256 of manifest.csv should begin with 23d83918aa49beda.

```bash
python scripts/make\\\_manifest.py --out data/manifest\\\_check
python -c "import hashlib; print(hashlib.sha256(open('data/manifest\\\_check/manifest.csv','rb').read()).hexdigest()\\\[:16])"
```

### Waterbirds

A publicly available version on Hugging Face (salman53/waterbirds) provides the images and labels but not the bird segmentation masks, which is needed for localization and background swaps. The script src/waterbirds\_hf.py therefore also downloads CUB-200-2011 from Caltech and matches each Waterbirds image to its original CUB photograph to recover the mask. 11,782 of 11,788 images were matched (99.1% with a clear best match), and the remaining 6 were excluded. Group counts per split agree with the official release apart from those 6 images. The Waterbirds notebook performs these steps automatically.

## Small demonstration

The following trains a small biased model for 2 epochs, audits 300 development images and computes their ground-truth labels.

```bash
python -m src.train\\\_pilot --model biased --epochs 2 --n\\\_train 2000 --seed 0 --out demo/models
python -m src.grad\\\_cam\\\_auditor --checkpoint demo/models/biased\\\_seed0.pt --split dev --limit 300 --out demo/audit
python -m src.shortcut\\\_criterion --checkpoint demo/models/biased\\\_seed0.pt --ids demo/audit/dev\\\_audit\\\_scores.csv --threshold 0.5 --out demo/criterion.csv
```

demo/audit/dev\_audit\_scores.csv contains the auditor features for each image, and demo/criterion.csv contains the ground-truth label. To use a trained model instead, pass checkpoints/synthetic/biased\_seed0.pt as the checkpoint.

## Main experiments

Synthetic study: open notebooks/TML\_CPWE\_final.ipynb in Google Colab and select Run all. It takes about 45 to 60 minutes on a T4 GPU, or 3 to 4 hours on CPU. The notebook verifies the manifest and model fingerprints, commits the evaluation protocol, trains the shortcut-strength models, runs all audits on the development and test splits, evaluates each seed, aggregates the results and produces the figures. Completed steps are saved to Google Drive and skipped if the notebook is run again.

The final tables and figures can be regenerated from the saved results:

```bash
python -m src.aggregate\\\_results --eval-dir results/final\\\_synthetic/eval --seeds 0 1 2 --strengths 60 75 97 --out results/final\\\_synthetic/summary\\\_regenerated
```

Waterbirds study: open notebooks/TML\_CPWE\_waterbirds.ipynb and select Run all (about 2.3 GPU hours on a T4). Settings: ResNet-50, 3 seeds, 8 epochs, a balanced validation subset of 532 images and a balanced test subset of 1,200 images (300 per group). Results are saved to results/waterbirds/.

## Checkpoints

The synthetic models are about 1 MB each and are included in checkpoints/synthetic/ (6 main models and 9 shortcut-strength models). Their SHA-256 fingerprints are listed in checkpoints/CHECKPOINTS.md, and the final notebook stops if a model does not match.

The Waterbirds ResNet-50 models are about 95 MB each and are not included. They can be retrained with the Waterbirds notebook, starting from torchvision's ResNet50\_Weights.IMAGENET1K\_V1. Their fingerprints are listed in checkpoints/WATERBIRDS\_CHECKPOINTS.md.

## Results

Test split, mean and standard deviation over 3 seeds. Full results are in results/final\_synthetic/summary/ and results/waterbirds/. Within biased restricts the evaluation to the biased model's own correct predictions. This is the stricter measure, since pooling both models allows a score to do well simply by distinguishing one model from the other.

|Score|Synthetic, within biased|Waterbirds, pooled|Waterbirds, within biased|
|-|-|-|-|
|Hybrid auditor (proposed)|0.990 ± 0.003|0.944 ± 0.006|0.943 ± 0.004|
|Swaps only|0.989 ± 0.003|0.919 ± 0.013|0.934 ± 0.005|
|Grad-CAM only|0.858 ± 0.045|0.866 ± 0.006|0.870 ± 0.004|
|Grad-CAM and confidence, no swaps|0.752 ± 0.152|0.864 ± 0.004|0.847 ± 0.009|
|Integrated Gradients, gray baseline|0.832 ± 0.036|seed 0 only|seed 0 only|
|Integrated Gradients, black baseline|0.366 ± 0.110|0.609|0.603|
|Integrated Gradients, blurred baseline|0.222 ± 0.015|seed 0 only|seed 0 only|
|Saliency|0.412 ± 0.059|0.526|0.491|
|Confidence only|0.660 ± 0.064|0.569|0.453|

On Waterbirds, paired bootstrap tests show the hybrid auditor outperforming both swaps only and Grad-CAM only in all 3 seeds (p < 0.05). On the synthetic data it outperforms Grad-CAM only in every seed but swaps only in just 1 of 3 seeds, which we treat as a tie.

In the shortcut-strength experiment, biased models trained at 60% or 75% background match largely ignore the background (1 to 2% of correct predictions are shortcut-reliant). At 90% this rises to 91%, and at 97% it is close to 100%.

## Compute

|Study|Hardware|Precision|Image size|GPU time|
|-|-|-|-|-|
|Synthetic final run, including 9 strength models|Colab Tesla T4|fp32|64x64|0.43 hours|
|Waterbirds final run, 6 ResNet-50 models and audits|Colab Tesla T4|fp16 training, fp32 audits|224x224|about 2.3 hours|

Per-step times and peak GPU memory are recorded in results/final\_synthetic/compute\_log.jsonl, results/final\_synthetic/summary/compute\_summary.json and the Waterbirds compute log in results/waterbirds/. Batch sizes were 128 for the small CNN, 64 for ResNet-50 training and 16 for the Waterbirds audits.

## Omitted or reduced experiments

* On Waterbirds, the gray and blurred Integrated Gradients baselines were run for seed 0 only; the black baseline was run for all seeds.
* Waterbirds audits use balanced subsets (532 validation and 1,200 test images) rather than the full splits. Accuracy by group was measured on the full splits.
* For the shortcut-strength models we report accuracy and reliance only. Auditor AUROC is not meaningful there: at 60% and 75% there are only about 10 to 20 reliant predictions per seed, and at 97% there are almost no robust ones.
* A rebuilt copy of Waterbirds was used because the official download was unavailable.

## Reuse, licenses and disclosures

All code in src/ and scripts/ was written by us, apart from calls to the libraries listed below. Grad-CAM is our own implementation using forward and backward hooks, checked against Captum's LayerGradCam (correlation 1.000 on non-empty maps).

|Resource|Use|License or terms|
|-|-|-|
|PyTorch, torchvision|Models, training, pretrained ResNet-50 (IMAGENET1K\_V1)|BSD-3-Clause|
|Captum|Integrated Gradients and Saliency|BSD-3-Clause|
|scikit-learn|Logistic regression, AUROC, average precision|BSD-3-Clause|
|NumPy, pandas, matplotlib, Pillow|Numerical work, tables, plots, image drawing|BSD, PSF-style and HPND|
|OpenCV|Inpainting of Waterbirds backgrounds|Apache-2.0|
|Hugging Face datasets, salman53/waterbirds|Source copy of Waterbirds images and labels|See the dataset card|
|CUB-200-2011 (Wah et al., 2011)|Bird photographs and segmentation masks|Research and non-commercial use only|
|Waterbirds (Sagawa et al., ICLR 2020)|Benchmark definition and splits|See the original release|
|(Beyond Accuracy, Li et al., NeurIPS 2024)|Read for background only; no code used|See its repository|

The Waterbirds models start from ImageNet-pretrained weights, and CUB images may overlap with ImageNet. We therefore make no claim that the Waterbirds results are free of that overlap.



## Individual contributions

Anissa Patel:
Trained biased and control CNNs with 3 seeds, deterministically, with verified checkpoints, and confirmed the biased model learned the shortcut.
Built the ground truth: a 14-swap background test that labels each correct prediction as shortcut-reliant or robust.
Built the hybrid auditor: size-adjusted Grad-CAM localization plus 2-swap confidence drop, combined by a logistic regression fitted on dev.
Added Integrated Gradients and Saliency as alternative attribution methods, with correctness and robustness checks.

Manvitha Sunkireddy:
Designed and generated the synthetic dataset.
Ran the final synthetic evaluation: protocol frozen before testing, baselines and ablations, 3 seeds, confidence intervals and paired tests.
Validated on Waterbirds: rebuilt the dataset with recovered bird masks, built real-image background swaps, trained ResNet-50 models and repeated the full evaluation.
Ran analyses: the shortcut-strength experiment, a failure gallery, a size-cue check and compute tracking.

