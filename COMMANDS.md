# Complete Commands — Mac to GitHub to Windows

---

## PART 1 — ON YOUR MAC (do this first)

### 1. Initialize git repo

```bash
cd /Users/atulyasingh/Desktop/SQM-CALC-Photovoltaic
git init
```

---

### 2. Create a .gitignore

Create a file called `.gitignore` at the root with this content:

```
# Python
__pycache__/
*.pyc
*.pyo
pv_env/
.env

# Data (too large for git)
data/
hf_dataset/

# Trained weights (too large for git)
*.pt
*.pth

# OS files
.DS_Store
Thumbs.db

# Jupyter checkpoints
.ipynb_checkpoints/
```

---

### 3. Stage and commit everything

```bash
git add .
git commit -m "Initial commit"
```

---

### 4. Create a new repo on GitHub

Go to https://github.com/new

- Repository name: `SQM-CALC-Photovoltaic`
- Set to Public or Private (your choice)
- Do NOT tick "Add a README" or "Add .gitignore" — leave those unchecked
- Click **Create repository**

---

### 5. Push to GitHub

Replace `YOUR_USERNAME` with your actual GitHub username:

```bash
git remote add origin https://github.com/YOUR_USERNAME/SQM-CALC-Photovoltaic.git
git branch -M main
git push -u origin main
```

It will ask for your GitHub username and password.
Note: GitHub no longer accepts passwords — you need a Personal Access Token.
Generate one at: https://github.com/settings/tokens
(Scopes needed: just tick `repo`)

---

---

## PART 2 — ON YOUR WINDOWS LAPTOP

Run all of these in **Command Prompt** or **PowerShell**.

---

### 1. Install Python (if not already installed)

Download Python 3.11 from https://www.python.org/downloads/
During install: tick **"Add Python to PATH"** — important.

Verify:

```
python --version
```

---

### 2. Install Git (if not already installed)

Download from https://git-scm.com/download/win
Use all default options during install.

Verify:

```
git --version
```

---

### 3. Clone the repo

Replace `YOUR_USERNAME` with your GitHub username:

```
git clone https://github.com/YOUR_USERNAME/SQM-CALC-Photovoltaic.git
cd SQM-CALC-Photovoltaic
```

---

### 4. Create and activate virtual environment

```
python -m venv pv_env
pv_env\Scripts\activate
```

You should see `(pv_env)` in your prompt.

---

### 5. Install dependencies

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scikit-learn matplotlib
pip install opencv-python pillow
pip install datasets huggingface_hub
```

Note: The first line installs PyTorch with CUDA 12.1 support (for NVIDIA GPU).
If you have no NVIDIA GPU on your Windows laptop, replace the first line with:

```
pip install torch torchvision
```

Verify PyTorch installed correctly:

```
python -c "import torch; print(torch.__version__)"
```

---

### 6. Create the data folder structure

```
mkdir data\all\train\images
mkdir data\all\train\labels
mkdir data\all\val\images
mkdir data\all\val\labels
mkdir data\all\test\images
mkdir data\all\test\labels
```

---

### 7. Download the dataset

Create a file called `download_data.py` in the root folder with this content:

```python
from huggingface_hub import snapshot_download
import os, shutil

print("Downloading dataset...")
local_dir = snapshot_download(
    repo_id="raphaelattias/overfitteam-geneva-satellite-images",
    repo_type="dataset",
    local_dir="hf_dataset"
)
print(f"Downloaded to: {local_dir}")
print("Files downloaded:")
for root, dirs, files in os.walk(local_dir):
    for f in files[:5]:
        print(os.path.join(root, f))
    if files:
        print(f"  ... ({len(files)} files in {root})")
```

Run it:

```
python download_data.py
```

Then check what structure came down:

```
dir hf_dataset
```

Copy files into the expected structure (adjust source path based on what you see):

```
xcopy hf_dataset\train\images\* data\all\train\images\
xcopy hf_dataset\train\labels\* data\all\train\labels\
xcopy hf_dataset\val\images\*   data\all\val\images\
xcopy hf_dataset\val\labels\*   data\all\val\labels\
xcopy hf_dataset\test\images\*  data\all\test\images\
xcopy hf_dataset\test\labels\*  data\all\test\labels\
```

---

### 8. Fix the CUDA bug in run.py

Open `photovoltaic-detection\run.py` in any text editor (Notepad, VS Code, etc.)

Find line 20 and replace:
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

Find line 47 and replace:
```python
loss_function = torch.nn.BCEWithLogitsLoss(weight=torch.FloatTensor([4]).cuda())
```
With:
```python
loss_function = torch.nn.BCEWithLogitsLoss(weight=torch.FloatTensor([4]).to(device))
```

---

### 9. Run the sanity check

Create `verify.py` in the root with this content:

```python
import torch
from photovoltaic_detection.process_data.data_loader import DataLoaderSegmentation
from photovoltaic_detection.model.unet import UNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

train_set = DataLoaderSegmentation(
    'photovoltaic-detection/data/all/train/images',
    'photovoltaic-detection/data/all/train/labels'
)
print(f"Train samples: {len(train_set)}")

img, mask = train_set[0]
print(f"Image shape: {img.shape}")
print(f"Mask shape:  {mask.shape}")

model = UNet(3, 1, False).to(device)
print("Model loaded OK")

test_input = torch.randn(1, 3, 250, 250).to(device)
out = model(test_input)
print(f"Output shape: {out.shape}")
print("All checks passed.")
```

```
python verify.py
```

---

### 10. Run training

```
cd photovoltaic-detection
python run.py
```

Training runs for 600 epochs. Progress prints every 25 epochs with time remaining.
You can leave it running — it saves the weights automatically when done.

Expected time:
- With NVIDIA GPU: 10–20 minutes
- CPU only: 3–6 hours

---

### 11. Weights file will be saved at:

```
photovoltaic-detection\model\trained_model.pt
```

This is your model. Keep it — this is what gets deployed to the backend in Phase II.

---

### 12. Evaluate the model

Create `evaluate.py` in the `photovoltaic-detection` folder:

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

```
python evaluate.py
```

---

## Summary Checklist

### Mac
- [ ] `git init`
- [ ] Create `.gitignore`
- [ ] `git add . && git commit -m "Initial commit"`
- [ ] Create repo on GitHub
- [ ] `git remote add origin ...` + `git push`

### Windows
- [ ] Install Python 3.11 (with PATH ticked)
- [ ] Install Git
- [ ] `git clone ...`
- [ ] Create + activate `pv_env`
- [ ] `pip install` all dependencies
- [ ] `mkdir data\all\...` folder structure
- [ ] Run `download_data.py`
- [ ] Copy dataset files into `data/all/`
- [ ] Fix 2 lines in `run.py`
- [ ] Run `verify.py` — confirm no errors
- [ ] Run `python run.py` — wait for training
- [ ] Run `evaluate.py` — confirm metrics
- [ ] `trained_model.pt` is your output
