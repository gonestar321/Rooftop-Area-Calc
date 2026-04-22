# Phase I — Training Guide

Complete step-by-step commands to go from zero to a trained `.pt` weights file.

---

## Prerequisites

You need Python 3.9+ and pip installed. Check:

```bash
python3 --version
pip3 --version
```

---

## Step 1 — Create a Virtual Environment

Always isolate dependencies. Run from anywhere you like:

```bash
python3 -m venv pv_env
source pv_env/bin/activate
```

You should see `(pv_env)` in your terminal prompt from here on.

---

## Step 2 — Install Dependencies

```bash
pip install torch torchvision
pip install numpy scikit-learn matplotlib
pip install opencv-python pillow
pip install datasets huggingface_hub   # for dataset download
```

Verify PyTorch sees your Mac GPU (MPS):

```bash
python3 -c "import torch; print(torch.backends.mps.is_available())"
```

Should print `True` on Apple Silicon (M1/M2/M3). If `False`, training still works on CPU.

---

## Step 3 — Navigate to the Project

```bash
cd /Users/atulyasingh/Desktop/SQM-CALC-Photovoltaic/photovoltaic-detection
```

All commands from here run from this directory.

---

## Step 4 — Download the Dataset from Hugging Face

Create this script at the project root as `download_data.py`:

```python
from huggingface_hub import snapshot_download
import os, shutil

print("Downloading dataset from Hugging Face...")
local_dir = snapshot_download(
    repo_id="raphaelattias/overfitteam-geneva-satellite-images",
    repo_type="dataset",
    local_dir="hf_dataset"
)
print(f"Downloaded to: {local_dir}")
```

Run it:

```bash
python3 download_data.py
```

Then inspect what structure was downloaded:

```bash
ls hf_dataset/
```

The dataset should contain train/val/test splits with `images/` and `labels/` subfolders.
Map them into the folder structure `run.py` expects:

```bash
mkdir -p data/all/train/images data/all/train/labels
mkdir -p data/all/val/images   data/all/val/labels
mkdir -p data/all/test/images  data/all/test/labels
```

Copy the files across (adjust source paths based on what `ls hf_dataset/` shows you):

```bash
cp hf_dataset/train/images/* data/all/train/images/
cp hf_dataset/train/labels/* data/all/train/labels/
cp hf_dataset/val/images/*   data/all/val/images/
cp hf_dataset/val/labels/*   data/all/val/labels/
cp hf_dataset/test/images/*  data/all/test/images/
cp hf_dataset/test/labels/*  data/all/test/labels/
```

Verify counts look right:

```bash
ls data/all/train/images | wc -l   # expect ~244
ls data/all/val/images   | wc -l   # expect ~30
ls data/all/test/images  | wc -l   # expect ~30
```

---

## Step 5 — Fix the Mac Compatibility Bug in run.py

The original `run.py` line 47 hardcodes `.cuda()` which crashes on Mac (no NVIDIA GPU).
Replace it with a device-aware version. Open `run.py` and change line 47 from:

```python
loss_function = torch.nn.BCEWithLogitsLoss(weight=torch.FloatTensor([4]).cuda())
```

to:

```python
loss_function = torch.nn.BCEWithLogitsLoss(weight=torch.FloatTensor([4]).to(device))
```

Also update the device line (line 20) to add MPS support for Apple Silicon:

```python
# Replace this:
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# With this:
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")
```

---

## Step 6 — Verify Everything Loads (Dry Run)

Before kicking off 600 epochs, do a quick sanity check:

```python
# save as verify.py and run: python3 verify.py
import torch
from process_data.data_loader import DataLoaderSegmentation
from model.unet import UNet

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")

train_set = DataLoaderSegmentation('data/all/train/images', 'data/all/train/labels')
print(f"Train samples: {len(train_set)}")

img, mask = train_set[0]
print(f"Image shape: {img.shape}")   # expect torch.Size([3, 248, 248])
print(f"Mask shape:  {mask.shape}")  # expect torch.Size([248, 248])

model = UNet(3, 1, False).to(device)
print("Model loaded OK")

test_input = torch.randn(1, 3, 250, 250).to(device)
out = model(test_input)
print(f"Forward pass output shape: {out.shape}")  # expect torch.Size([1, 1, 250, 250])
print("All checks passed.")
```

```bash
python3 verify.py
```

If this passes without errors you're ready to train.

---

## Step 7 — Run Training

```bash
python3 run.py
```

Training will print progress every 25 epochs:

```
Epoch n. 0   Train Loss 0.63  Train Iou 0.21  Time Remaining 42.3 min
Epoch n. 0   Val Loss   0.61  Val Iou   0.19
----------------------------------------------
Epoch n. 25  Train Loss 0.41  Train Iou 0.48  Time Remaining 38.1 min
...
```

### Expected training time

| Hardware            | Estimated Time  |
|---------------------|-----------------|
| Apple M1/M2/M3 (MPS)| 25 – 45 minutes |
| CPU only (Intel Mac)| 3 – 6 hours     |
| NVIDIA GPU (CUDA)   | 8 – 15 minutes  |

---

## Step 8 — Output

When training completes, your weights file will be saved at:

```
photovoltaic-detection/model/trained_model.pt
```

This is the file you will deploy to the backend. It contains all learned weights (~50 MB).

---

## Step 9 — Evaluate on Test Set

After training, run a quick evaluation to confirm quality:

```python
# save as evaluate.py and run: python3 evaluate.py
import torch
from torch.utils.data import DataLoader
from process_data.data_loader import DataLoaderSegmentation
from process_data.import_test import test_model
from model.unet import UNet

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

test_set    = DataLoaderSegmentation('data/all/test/images', 'data/all/test/labels', augment=False)
test_loader = DataLoader(test_set, batch_size=5, shuffle=False, num_workers=0)

model = UNet(3, 1, False).to(device)
model.load_state_dict(torch.load('model/trained_model.pt', map_location=device))
model.eval()

iou, acc, recall, precision = test_model(test_loader, model)
print(f"IoU:       {iou:.4f}   (target: ~0.77)")
print(f"Accuracy:  {acc:.4f}   (target: ~0.97)")
print(f"Recall:    {recall:.4f}")
print(f"Precision: {precision:.4f}")
```

```bash
python3 evaluate.py
```

---

## What You Have After Phase I

```
model/trained_model.pt     ← deploy this to backend
model/unet.py              ← backend needs this too (model architecture)
```

These two files are everything needed for Phase II (batch inference API).
The training data, labeling tools, and training scripts stay here — they are not needed
on the backend.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'process_data'`**
You must run commands from inside `photovoltaic-detection/`, not from the parent folder.

**`RuntimeError: Expected all tensors to be on the same device`**
You hit the `.cuda()` bug — make sure you applied the fix in Step 5.

**`FileNotFoundError: data/all/train/images`**
The data folder structure is wrong. Re-check Step 4 and verify with `ls data/all/train/images`.

**Training loss not decreasing after 100 epochs**
Normal — the learning rate scheduler decays lr every 60 epochs. Loss will plateau then
drop again. Let it run the full 600 epochs.

**MPS device errors on older macOS**
MPS requires macOS 12.3+. If you're below that, fall back to CPU by changing device to
`torch.device('cpu')` in `run.py`.
