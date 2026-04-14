# FYP-Code

This repository contains the code used across the main parts of the project:

- preparing stereo datasets for training and testing
- fine-tuning `RAFT-Stereo` with LoRA adapters
- evaluating the base model or a fine-tuned LoRA checkpoint
- running the `UStyle` underwater style transfer pipeline

The two folders you will probably use most are:

- `Fine-Tuning/` for stereo depth / disparity work
- `UStyle/` for stylisation experiments

## Repository layout

```text
FYP-Code/
├── Fine-Tuning/         # LoRA fine-tuning and evaluation for RAFT-Stereo
├── UStyle/              # underwater style transfer code
├── process-dataset.py   # creates train / val / test splits
├── environment.yaml     # conda environment for the project
└── README.md
```

## Setup

From the project root:

```bash
conda env create -f environment.yaml
conda activate FYP-Code
```

If you are only working inside `Fine-Tuning/`, there is also a small `requirements.txt` there, but the root conda environment is the safer starting point for the whole repo.

## 1. Prepare a dataset split

The script at the root of the repo, `process-dataset.py`, takes a source stereo dataset and copies a fixed number of samples into `train`, `val`, and `test` folders.

Before running it, edit these values inside the script:

- `DATASET_TYPE` to point at the source dataset you want to sample from
- `OUTPUT_TYPE` to choose the output folder name under `Datasets/`
- `splits` to control how many images go into train / val / test

Then run:

```bash
python process-dataset.py
```

The script expects the source data to look like this:

```text
<source>/
├── disparity/
└── images/
    ├── left/
    └── right/
```

It creates this structure:

```text
Datasets/<output_type>/
├── train/
│   ├── disparity/
│   ├── left/
│   └── right/
├── val/
│   ├── disparity/
│   ├── left/
│   └── right/
└── test/
    ├── disparity/
    ├── left/
    └── right/
```

## 2. Fine-tune RAFT-Stereo with LoRA

All of the stereo fine-tuning code lives in `Fine-Tuning/`.

Move into that folder first:

```bash
cd Fine-Tuning
```

### What the fine-tuning code does

- `train.py` runs LoRA fine-tuning
- `test_model.py` evaluates either the pretrained model or a LoRA checkpoint
- `model.py` loads RAFT-Stereo and injects LoRA layers
- `lora.py` defines the LoRA wrappers and save/load helpers
- `config.yaml` holds the main training settings

### Dataset layout expected by training

`train.py` expects datasets under:

```text
Fine-Tuning/Datasets/<dataset_name>/<split>/
├── left/
├── right/
└── disparity/
```

The default dataset root is controlled by `config.yaml`:

```yaml
dataset_root: "Datasets"
dataset_name: "augmented"
```

So in practice, if you train from inside `Fine-Tuning/`, your data should normally end up at something like:

```text
Fine-Tuning/Datasets/augmented/train/left
Fine-Tuning/Datasets/augmented/train/right
Fine-Tuning/Datasets/augmented/train/disparity
```

### Start training

Use the config file as-is:

```bash
python train.py
```

Or override the dataset from the command line:

```bash
python train.py --dataset original
python train.py --dataset augmented
```

Useful settings in `Fine-Tuning/config.yaml`:

- `dataset_name`: chooses which dataset folder to train on
- `img_size`: resize before training; set to `null` to keep full resolution
- `batch_size`: batch size per step
- `grad_accum_steps`: used to simulate a larger effective batch size
- `lora_rank` and `lora_alpha`: LoRA capacity / scaling
- `epochs`, `lr`, `weight_decay`: normal training controls

### Outputs

Training saves LoRA-only checkpoints to:

```text
Fine-Tuning/outputs/lora_<dataset_name>_r<rank>/
├── lora_best.pth
└── checkpoints/
```

That means the saved files are small compared to a full model checkpoint.

## 3. Test the pretrained model or a LoRA checkpoint

From inside `Fine-Tuning/`:

Evaluate the pretrained RAFT-Stereo model:

```bash
python test_model.py --dataset augmented --split test
```

Evaluate a LoRA checkpoint:

```bash
python test_model.py --dataset augmented --split test --lora-path outputs/lora_augmented_r8/lora_best.pth
```

You can also point directly to a dataset folder:

```bash
python test_model.py --dataset-dir /path/to/dataset
```

The evaluation script reports:

- `EPE`
- `D1`
- `MAE`

It also has support for testing processed `SQUID` site folders:

```bash
python test_model.py --dataset SQUID --site Satil
python test_model.py --dataset SQUID --test-squid
```

## 4. Working with the LoRA helpers directly

If you need the actual adapter utilities, they are in `Fine-Tuning/lora.py`.

Main functions there:

- `inject_lora(...)` adds LoRA layers to targeted modules
- `get_lora_params(...)` returns only trainable LoRA parameters
- `save_lora_weights(...)` saves LoRA tensors only
- `load_lora_weights(...)` loads a saved LoRA checkpoint back into an injected model

That is the part of the project to look at if you want to change which parts of RAFT-Stereo are adapted.

## 5. Run UStyle

The `UStyle/` folder is separate from the stereo fine-tuning code. It is used for underwater style transfer and includes training, finetuning, and inference scripts.

Move into the folder:

```bash
cd UStyle
```

Main entry points:

- `train.py` for model training
- `fusion_all.py` for style transfer across sets of images
- `get_depth.py` for generating depth information used by the pipeline
- `stereo_test.py` for stereo-related testing in the UStyle workflow

Typical commands:

```bash
python train.py
python fusion_all.py
python get_depth.py
```

The repo already includes example inputs under `UStyle/inputs/`.

## A couple of practical notes

- `Fine-Tuning/model.py` will try to use the local `RAFT-Stereo/` folder and the checkpoint in `Fine-Tuning/checkpoints/raftstereo-middlebury.pth`.
- The dataset loader supports disparity files in `.npy`, `.pfm`, `.png`, `.tif`, and `.tiff`.
- If you resize images during training, that behaviour is controlled in `Fine-Tuning/config.yaml`.

## Quick start

If you just want the shortest path back into the project:

```bash
conda env create -f environment.yaml
conda activate FYP-Code
cd Fine-Tuning
python train.py --dataset augmented
python test_model.py --dataset augmented --split test
```
