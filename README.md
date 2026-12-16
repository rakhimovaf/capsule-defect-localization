# Capsule Defect Localization Under Simulated Lighting Changes

Computer Vision final project at Central Asian University.

## Team

- Zuhra Rahimova — 230104
- Fotima Rahimova — 230108
- Aziza Hamidova — 230268

## Research question

Does brightness and contrast augmentation of defect-free training images improve PatchCore’s localization of capsule defects under simulated lighting changes?

We compare two versions of PatchCore: a baseline built from original normal images and an augmented version built from originals and brightness/contrast copies.

This project evaluates an existing method. It does not introduce a new model architecture.

## Dataset

We use the capsule category of MVTec AD.

- Original normal images: 219
- Training split: 175 normal images
- Validation split: 44 normal images
- Test set: 132 images — 23 normal and 109 defective
- Defect types: crack, faulty imprint, poke, scratch and squeeze

Training uses only defect-free images. Test masks provide reference defect locations for evaluation.

Sources:

- [Official MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- [Hugging Face mirror used by the notebook](https://huggingface.co/datasets/TheoM55/mvtec_all_objects_split)

The notebook uses the capsule.train and capsule.test splits from the mirror. MVTec AD is provided under the CC BY-NC-SA 4.0 licence; follow the dataset’s usage terms.

## Method

We use PatchCore from Anomalib 2.7.1 with an ImageNet-pretrained WideResNet50-2 backbone.

1. Resize images to 256 × 256.
2. Centre-crop to 224 × 224 and apply ImageNet normalization.
3. Extract patch features from layer2 and layer3.
4. Select representative normal features for a memory bank.
5. Compare new image features with their nearest stored normal features.
6. Display anomaly scores as a heatmap.

The backbone weights remain unchanged. Higher anomaly scores indicate a greater difference from stored normal features; they are not probabilities or confirmed defect labels.

Masks receive the same spatial resize and crop, using nearest-neighbour interpolation.

### Baseline and augmented versions

| Setting | Baseline | Augmented |
|---|---|---|
| Training input | 175 original normal images | 175 originals plus 525 altered copies |
| Total image versions | 175 | 700 |
| Backbone | Frozen WideResNet50-2 | Same |
| Feature layers | layer2 and layer3 | Same |
| Final memory-bank size | 13,720 × 1,536 | Same |
| Seed | 42 | 42 |

For the augmented version, each original image has three additional copies with brightness and contrast factors sampled from 0.8–1.2.

These are 700 image versions, not 700 independent capsules. Brightness is applied first, followed by contrast adjustment around the image’s mean pixel value. Values are clipped and rounded before preprocessing.

Both variants use the same final memory-bank size to help isolate the effect of augmentation. Their preparation time and candidate feature-pool sizes are different.

## Evaluation

Both variants are evaluated on the same 132 test images under nine conditions:

- Clean: no lighting adjustment.
- In-range: brightness 0.8 and 1.2; contrast 0.8 and 1.2.
- Stress tests: brightness 0.6 and 1.4; contrast 0.6 and 1.4.

Each altered test condition changes one factor while keeping the other at 1.0.

These are simulated pixel changes, not physical lighting experiments.

The primary metric is pooled Pixel Average Precision (Pixel AP), computed from raw anomaly scores and reference masks at 224 × 224 resolution. Higher is better. Pixel AP is not classification accuracy.

## Recorded results

The following values come from the original notebook run with seed 42.
| Condition | Baseline Pixel AP | Augmented Pixel AP |
|---|---:|---:|
| Clean | 0.4599 | 0.4618 |
| Brightness 0.8 | 0.4621 | 0.4597 |
| Brightness 1.2 | 0.2240 | 0.4590 |
| Contrast 0.8 | 0.4615 | 0.4588 |
| Contrast 1.2 | 0.3336 | 0.4809 |
| Brightness 0.6 | 0.4684 | 0.4613 |
| Brightness 1.4 | 0.1296 | 0.4105 |
| Contrast 0.6 | 0.4612 | 0.4575 |
| Contrast 1.4 | 0.0888 | 0.2185 |

### Clean-condition secondary metrics

| Metric | Baseline | Augmented |
|---|---:|---:|
| Pixel AUROC | 0.9873 | 0.9873 |
| Image AUROC | 0.9653 | 0.9565 |

Augmentation improved Pixel AP in the four increased-brightness and increased-contrast conditions. The largest absolute gain was +0.2809 at brightness 1.4.

It did not improve every condition. Clean Pixel AP was nearly unchanged, and the darker or lower-contrast conditions showed small decreases.

These are descriptive results from one seed, without confidence intervals or statistical significance testing.

## Run the experiment

Main notebook:

[Capsule_PatchCore_Reviewed.ipynb](Capsule_PatchCore_Reviewed.ipynb)

[Open in Google Colab](https://colab.research.google.com/github/rakhimovaf/capsule-defect-localization/blob/main/Capsule_PatchCore_Reviewed.ipynb)

1. Open the notebook in Google Colab.
2. Select Runtime → Change runtime type → T4 GPU, then save.
3. Connect to the runtime.
4. Run the notebook cells in order, starting with package installation.
5. The notebook downloads the dataset, creates the split, builds both memory banks and evaluates the models.
6. Save the generated model files, CSV results and prediction files before disconnecting.

The notebook requires CUDA as written. If Colab cannot allocate a GPU because of usage limits, use an available CUDA GPU runtime.

The first installation cell is:

%pip -q install anomalib==2.7.1 datasets gradio

The notebook contains the complete experiment, including:

- Dataset download and split.
- Preprocessing.
- Baseline memory-bank construction.
- Brightness and contrast augmentation.
- Augmented memory-bank construction.
- Clean and altered-condition evaluation.
- Result tables, graphs and heatmaps.
- A Gradio demonstration.

The notebook preserves the original recorded outputs. The reorganized version was not rerun end to end. Rerunning it performs a new experiment; exact numerical reproduction across hardware and dependency versions is not guaranteed.

## Generated files

The notebook writes outputs to /content/ in Colab, including:

- capsule_baseline.pt
- capsule_augmented.pt
- clean_comparison.csv
- lighting_results.csv
- all_results_seed42.csv
- baseline_predictions.npz
- augmented_predictions.npz
- heatmap_max.npy

It also provides a progress-backup step. Download later-created visualization files separately if they are not included in that backup.

Model checkpoints and the full dataset are not bundled in this repository. Follow the notebook to generate the experiment outputs.

## Website demonstration

[Open the browser demonstration](https://azikham-capsule-defect-localization.static.hf.space)

The demonstration lets users select a dataset example or upload an image, adjust brightness and contrast, and compare both models’ heatmaps. Models download on the first visit, and analysis runs in the browser.

The website uses reproduced models, because the original Colab checkpoints were not available to its builder. Their clean Pixel AP values are:

- Baseline: 0.4608
- Augmented: 0.4626

These differ slightly from the original notebook results above. Website outputs and original recorded results must not be treated as coming from identical model files.

The website is supplementary. The notebook is the source of the reported experiment. This README does not provide setup instructions for the website source code.

## Heatmap interpretation
- Bright colours indicate higher anomaly scores, not confirmed defects.
- Both models use a shared display scale.
- Scores above the display limit can appear saturated.
- Reference masks are dataset annotations, not model predictions.
- Background regions can receive high scores.
- Arbitrary uploaded images have no reference mask, so the demo cannot calculate their localization performance.

The original notebook derives its shared display limit from normal validation images. This limit is for visualization, not a normal/defective decision threshold.

## Limitations and remaining work

- Only the capsule category was studied.
- Results use one seed: 42.
- Lighting changes are simulated, not measured under physical lighting.
- Heatmaps may highlight normal background regions.
- No validated deployment decision threshold is provided.
- An exploratory test example was inspected during development; we do not claim a fully test-blind development process.
- Brightness-only and contrast-only training variants remain incomplete.
- Three-seed evaluation, AU-PRO, bootstrap confidence intervals and systematic defect-type/size analysis remain incomplete.

This is a university research demonstration, not a medical or safety inspection tool.

## References

- Roth et al. Towards Total Recall in Industrial Anomaly Detection. CVPR, 2022.
- Bergmann et al. MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR, 2019.
- Akcay et al. Anomalib: A Deep Learning Library for Anomaly Detection. ICIP, 2022.
- Zagoruyko and Komodakis. Wide Residual Networks. BMVC, 2016.

## AI assistance

AI tools assisted with code development, writing and presentation preparation. The team is responsible for understanding the implementation, checking the results and explaining the project’s limitations.
