##  Semantic Mask Refinement: Repository & Results Reproduction Guide

This repository contains the implementation of our proposed Semantic Mask Refinement framework for Machine Vision Perception class. This readme provides an overview of the repository structure, instructions for dataset preparation, and steps to reproduce our evaluation results.

---

## Methodology Overview
Our semantic mask refinement framework consists of a two-stage pipeline:

- Stage 1: A Baseline UNet-based segmenter generates initial coarse masks.
- Stage 2: A Diffusion Refiner iteratively improves the coarse semantic masks.

## Model Checkpoints

We provide pre-trained checkpoints for both the Stage 1 (Baseline UNet) and the Stage 2 (Diffusion Refiner).

* [Download `checkpoints` directory (Stage 1(Baseline Unet))](https://drive.google.com/drive/folders/1xEMOna2gTEzWEcK_s3OX8UILLQ6P676e?usp=sharing) and save to `~/semantic-mask-refinement`
* [Download `diff_checkpoints` directory (Stage 2(Diffusion Refiner))](https://drive.google.com/drive/folders/1j2fGEcISvhprkI_abuLipyXdOmfa197i?usp=sharing) and save to `~/semantic-mask-refinement`
* [Download `latent_diff_checkpoints` directory (Stage 2 (Diffusion Refiner with LATENT Diffusion))](https://drive.google.com/drive/folders/1xSYa6gMwqMQuYJL9OBu9P_KfrFcESoAE?usp=sharing) and save to `~/semantic-mask-refinement`

## Result Reproduction

#### 0.) Create the Environment

Run the following command to create the environment (it will be named according to the `environment.yaml` file):

   ```
   conda env create -f environment.yaml
   ```
   ```
   conda activate mvp
   ```

We use the **Oxford-IIIT Pet Dataset** for training and evaluation.

### 1.) Download the dataset for Stage 1 (Baseline Unet) by running 
```
python3 create_oxford_coarse_ds.py --dataset_dir data/oxford
```

Make sure the data resides in ```~/semantic-mask-refinement/data/oxford```

### 2.) Train Stage 1: Baseline UNet

Train the initial baseline segmenter to generate coarse predictions.

```
python3 train_baseline.py 
```
Alternatively, you may skip this step by downloading our Stage 1 checkpoint provided above.

### 3.) Generate datset of coarse segemntation masks that are going to be refined by Stage 2 (Diffusion Refiner) by running
```
python3 create_oxford_coarse_ds.py --dataset_dir data/oxcoarse --checkpoint_path checkpoints/baseline_oxpets_30_{experiment_id}.pth
```
Before running this, make sure you have downloaded (checkpoints section) or trained (step 2.) the Stage 1 (Baseline Unet) and saved in `checkpoints/baseline_oxpets_30_{experiment_id}.pth`

`Note: In the pre-trained checkpoint provided we use the 30th epoch because it achieved the best performance: checkpoints/baseline_oxpets_30_2bv61tv1.pth`


### 4.) Stage 2: Diffusion Refiner

Train the diffusion refiner to refine coarse segmentation masks.
```
python3 train_diff.py --perturb_percentage 0.05
```
The argument `--perturb_percentage 0.05` specifies the maximum probability of flipping a coarse mask pixel value.

Alternatively, you may skip this step by downloading our Stage 2 checkpoint provided (checkpoints section).

### 5.) Evaluating DiffusionRefiner
Run the following script for evaluation of Stage 1 (Baseline Unet)
```
python3 evaluate_baseline.py --model_path checkpoints/baseline_oxpets_30_{experiment_id}.pth --data_root_dir data/oxcoarse/
```


Run the following script for evaluation of Stage 2 (Diffusion Refiner)
```
python3 evaluate_diff.py --model_path diff_checkpoints/{diff_experiment_id}/checkpoint_2000/ --data_root_dir data/oxcoarse/
```

### 6.) Visualization
To generate visualizations of refined masks run
```
python3 anaylise_ind_refinments.py --model_path diff_checkpoints/{diff_experiment_id}/checkpoint_2000/ --data_root_dir data/oxcoarse/
```

### 7.) Number of Diffusion Steps vs Refinement Quality Trade-off
To perform the trade-off analysis of Diffusion Steps vs Refinement Quality run
```
python3 diffuser_analysis.py --model_path diff_checkpoints/{diff_experiment_id}/checkpoint_2000/ --data_root_dir data/oxcoarse/
```

---

### 8.) Latent diffusion 
As a seperate architecture, in replacement of Stage 2 we introduced Latent Diffusion, that performs the Diffusion Refinement in latent space instead of image space. To train latent diffusion run
```
python3 train_latent_diff.py 
```
### 9.) Evaluating DiffusionRefiner using Latent Diffusion
Run the following script for evaluation of Stage 2 (Diffusion Refiner) using the Latent Diffusion
```
python3 evaluate_latent_diff.py --model_path latent_diff_checkpoints/{latent_diff_experiment_id}/checkpoint_1000/ --data_root_dir data/oxcoarse/
```