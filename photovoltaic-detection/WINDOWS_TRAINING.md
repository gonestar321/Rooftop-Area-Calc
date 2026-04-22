# Windows Training Setup — Run These In Order

Open Command Prompt or PowerShell and run each step sequentially.

---

## 1. Install Python 3.11
Download from https://www.python.org/downloads/
During install — tick "Add Python to PATH" then click Install Now.

Verify:
```
python --version
```

---

## 2. Install Git
Download from https://git-scm.com/download/win
Use all default options.

Verify:
```
git --version
```

---

## 3. Clone the repo
```
git clone https://github.com/gonestar321/Rooftop-Area-Calc.git
cd Rooftop-Area-Calc\photovoltaic-detection
```

---

## 4. Create and activate virtual environment
```
python -m venv pv_env
pv_env\Scripts\activate
```

You should see (pv_env) in your prompt.

---

## 5. Install dependencies

If you have an NVIDIA GPU:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

If no NVIDIA GPU (CPU only):
```
pip install torch torchvision
```

Then install the rest:
```
pip install numpy scikit-learn matplotlib opencv-python pillow huggingface_hub datasets
```

---

## 6. Create data folders
```
mkdir data\all\train\images
mkdir data\all\train\labels
mkdir data\all\val\images
mkdir data\all\val\labels
mkdir data\all\test\images
mkdir data\all\test\labels
```

---

## 7. Download the dataset
Create a file called download_data.py in the current folder with this content:

```python
from huggingface_hub import snapshot_download
import os, shutil

print("Downloading dataset...")
local_dir = snapshot_download(
    repo_id="raphaelattias/overfitteam-geneva-satellite-images",
    repo_type="dataset",
    local_dir="hf_dataset"
)
print(f"Done. Downloaded to: {local_dir}")
```

Run it:
```
python download_data.py
```

---

## 8. Copy dataset into correct folders
```
xcopy hf_dataset\train\images\all\*       data\all\train\images\ /Y
xcopy hf_dataset\train\labels\all\*      data\all\train\labels\ /Y
xcopy hf_dataset\val\images\all\*         data\all\val\images\ /Y
xcopy hf_dataset\val\labels\all\*        data\all\val\labels\ /Y
xcopy hf_dataset\test\images\all\*        data\all\test\images\ /Y
xcopy hf_dataset\test\labels\all\*       data\all\test\labels\ /Y
```

Verify counts:
```
dir data\all\train\images | find "File(s)"
dir data\all\val\images   | find "File(s)"
dir data\all\test\images  | find "File(s)"
```

---

## 9. Fix the CUDA bug in run.py

Open run.py in any text editor and make these 2 changes:

CHANGE 1 — Line 20, replace:
```python
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
With:
```python
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")
```

CHANGE 2 — Line 47, replace:
```python
loss_function = torch.nn.BCEWithLogitsLoss(weight=torch.FloatTensor([4]).cuda())
```
With:
```python
loss_function = torch.nn.BCEWithLogitsLoss(weight=torch.FloatTensor([4]).to(device))
```

---

## 10. Verify everything loads correctly

Create verify.py in the current folder:

```python
import torch
from process_data.data_loader import DataLoaderSegmentation
from model.unet import UNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

train_set = DataLoaderSegmentation('data/all/train/images', 'data/all/train/labels')
print(f"Train samples: {len(train_set)}")

img, mask = train_set[0]
print(f"Image shape: {img.shape}")
print(f"Mask shape:  {mask.shape}")

model = UNet(3, 1, False).to(device)
test_input = torch.randn(1, 3, 250, 250).to(device)
out = model(test_input)
print(f"Output shape: {out.shape}")
print("All checks passed — ready to train.")
```

Run it:
```
python verify.py
```

All checks passed means you are good to go.

---

## 11. Run training
```
python run.py
```

Progress prints every 25 epochs with time remaining.
Do not close the terminal — let it finish.

Expected time:
- NVIDIA GPU  →  10–20 minutes
- CPU only    →  3–6 hours

---

## 12. Weights saved automatically at:
```
model\trained_model.pt
```

That file is everything you need for the backend. Transfer it back to your Mac via
Google Drive, AirDrop, or USB once training is done.

---

## 13. Evaluate the model (optional but recommended)

Create evaluate.py in the current folder:

```python
import torch
from torch.utils.data import DataLoader
from process_data.data_loader import DataLoaderSegmentation
from process_data.import_test import test_model
from model.unet import UNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

Run it:
```
python evaluate.py
```

---

## Checklist

- [ ] Python 3.11 installed with PATH ticked
- [ ] Git installed
- [ ] Repo cloned
- [ ] Virtual environment created and activated
- [ ] Dependencies installed
- [ ] Data folders created
- [ ] Dataset downloaded
- [ ] Dataset copied into data/all/
- [ ] Bug fixed in run.py (2 lines)
- [ ] verify.py passed
- [ ] python run.py completed
- [ ] model/trained_model.pt exists
- [ ] evaluate.py shows ~0.77 IoU
