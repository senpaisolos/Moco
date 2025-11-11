# Self-Supervised Learning for Medical Image Classification
## Momentum Contrast (MoCo) on Chest X-Ray Dataset

**Complete Execution Guide & Documentation**

---

## 📋 Table of Contents
- [Quick Start](#-quick-start)
- [Overview](#-overview)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Dataset Setup](#-dataset-setup)
- [Execution Steps](#-execution-steps)
- [Configuration Options](#-configuration-options)
- [Troubleshooting](#-troubleshooting)
- [Expected Results](#-expected-results)
- [Using Trained Model](#-using-trained-model)
- [Project Details](#-project-details)

---

## 🚀 Quick Start

### For Google Colab (Recommended - Takes 5 minutes)

1. **Upload to Colab**
   - Go to https://colab.research.google.com
   - Click `File > Upload notebook`
   - Upload `moco_medical_imaging.ipynb`

2. **Enable GPU**
   - Click `Runtime > Change runtime type`
   - Select `GPU` from Hardware accelerator
   - Click `Save`

3. **Setup Kaggle Credentials**
   
   **Method A: Using Colab Secrets (Most Secure)**
   ```python
   # Add this code in Cell 9 (replace existing code)
   from google.colab import userdata
   import os
   
   os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')
   os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
   ```
   - Click 🔑 icon in left sidebar
   - Add secrets: `KAGGLE_USERNAME` and `KAGGLE_KEY`
   - Get your credentials from https://www.kaggle.com/settings/account
   - Enable notebook access for both secrets

4. **Run All Cells**
   - Click `Runtime > Run all`
   - Training will take 1-2 hours on GPU

**That's it!** 🎉

### For Quick Testing (10 minutes)
Modify Cell 8 before running:
```python
BATCH_SIZE = 16
EPOCHS_PRETRAIN = 2     # Just for testing
EPOCHS_FINETUNE = 2     # Just for testing
```

---

## 📖 Overview

This notebook implements **Momentum Contrast (MoCo)** for medical image classification on chest X-rays.

**What it does:**
1. **Phase 1 (Pre-training)**: Learns from ~17,000 unlabeled X-rays using self-supervised learning
2. **Phase 2 (Fine-tuning)**: Trains classifier on ~2,500 labeled images
3. **Phase 3 (Evaluation)**: Tests on ~850 held-out images and generates visualizations

**Classes:**
- COVID-19
- Lung Opacity
- Normal
- Viral Pneumonia

**Key Benefits:**
- Requires only 20% labeled data
- Better generalization
- Robust feature learning
- Achieves 85-95% accuracy

---

## 📦 Requirements

### Python & Packages
```
Python 3.8+
torch >= 1.9.0
torchvision >= 0.10.0
numpy >= 1.19.0
matplotlib >= 3.3.0
seaborn >= 0.11.0
scikit-learn >= 0.24.0
tqdm >= 4.62.0
pandas >= 1.3.0
pillow >= 8.0.0
kaggle >= 1.5.12
jupyter >= 1.0.0
```

### Hardware
**Recommended:**
- GPU with 8GB+ VRAM (NVIDIA with CUDA)
- 16GB+ RAM
- 10GB free disk space

**Minimum:**
- CPU (very slow, not recommended for full training)
- 8GB RAM
- 10GB disk space

---

## 🔧 Installation

### Option 1: Google Colab (Easiest - No Installation Needed)
All packages are pre-installed. Just enable GPU runtime.

### Option 2: Local Installation

**Step 1: Create Virtual Environment**
```bash
python -m venv moco_env
source moco_env/bin/activate  # Windows: moco_env\Scripts\activate
```

**Step 2: Install Dependencies**
```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn tqdm pandas pillow kaggle jupyter
```

**Step 3: Verify GPU (Optional but Recommended)**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

---

## 📊 Dataset Setup

### Automatic Download (Recommended)

**Step 1: Get Kaggle API Credentials**
1. Go to https://www.kaggle.com
2. Sign in or create account
3. Go to Account Settings → API
4. Click "Create New API Token"
5. Download `kaggle.json`

**Step 2: Setup Credentials**

**For Google Colab:**
```python
# Option A: Upload kaggle.json
from google.colab import files
uploaded = files.upload()  # Upload your kaggle.json

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

```python
# Option B: Use Colab Secrets (Recommended)
from google.colab import userdata
import os

os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')
os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
```

**For Local Installation:**
```bash
# Linux/Mac
mkdir -p ~/.kaggle
cp /path/to/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Windows
mkdir %USERPROFILE%\.kaggle
copy kaggle.json %USERPROFILE%\.kaggle\
```

**Step 3: Run Download Cells**
- Cell 9: Sets Kaggle credentials
- Cell 10: Downloads and extracts dataset
- Wait ~5-10 minutes for download

### Manual Download (Alternative)
1. Visit: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database
2. Click "Download"
3. Extract to: `./COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset`

### Verify Dataset Structure
```
COVID-19_Radiography_Dataset/
└── COVID-19_Radiography_Dataset/
    ├── COVID/images/
    ├── Lung_Opacity/images/
    ├── Normal/images/
    └── Viral Pneumonia/images/
```

---

## ▶️ Execution Steps

### Step-by-Step Guide

**Cell 1: Setup & Imports**
- Installs all packages
- Sets device (GPU/CPU)
- Initializes random seeds
- **Action**: Just run it

**Cell 2: Medical Augmentation**
- Creates augmentation pipeline for X-rays
- **Action**: Run to create augmentation functions

**Cell 3: Dataset Classes**
- Defines data loading classes
- **Action**: Run to create dataset handlers

**Cell 4: MoCo Architecture**
- Builds MoCo model with ResNet-18
- **Action**: Run to create model architecture

**Cell 5: Training Functions**
- Pre-training and fine-tuning functions
- **Action**: Run to define training loops

**Cell 6: Evaluation Functions**
- Metrics calculation and visualization
- **Action**: Run to create evaluation tools

**Cell 7: Grad-CAM**
- Attention visualization setup
- **Action**: Run to create Grad-CAM functions

**Cell 8: Configuration**
- Set hyperparameters
- **Action**: Modify if needed, then run
- **Default**: 100 pre-train epochs, 50 fine-tune epochs

**Cells 9-10: Dataset Download**
- Downloads COVID-19 X-ray dataset
- **Action**: Ensure Kaggle credentials are set, then run
- **Time**: 5-10 minutes

**Cell 11: Prepare Datasets**
- Splits data into unlabeled/labeled sets
- **Action**: Run after dataset is downloaded
- **Output**: Shows dataset statistics

**Pre-training Cells**
- Trains MoCo model on unlabeled data
- **Action**: Run sequentially
- **Time**: 1-2 hours on GPU (100 epochs)
- **Output**: Training loss curve, saved checkpoints

**Fine-tuning Cells**
- Trains classifier on labeled data
- **Action**: Run after pre-training
- **Time**: 15-30 minutes on GPU (50 epochs)
- **Output**: Training/validation curves

**Evaluation Cells**
- Tests model and generates visualizations
- **Action**: Run after fine-tuning
- **Output**: Metrics, confusion matrix, t-SNE, Grad-CAM

### Complete Run Command (After Setup)
In Colab/Jupyter: `Runtime > Run all` or `Cell > Run All`

---

## ⚙️ Configuration Options

### Quick Configurations

**1. Quick Test (5-10 minutes)**
```python
DATA_ROOT = './COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset'
BATCH_SIZE = 16
EPOCHS_PRETRAIN = 2
EPOCHS_FINETUNE = 2
IMAGE_SIZE = 112
DEVICE = device
```

**2. Standard Training (1-2 hours)**
```python
DATA_ROOT = './COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset'
BATCH_SIZE = 64
EPOCHS_PRETRAIN = 100
EPOCHS_FINETUNE = 50
IMAGE_SIZE = 224
DEVICE = device
```

**3. High Performance (4-6 hours)**
```python
DATA_ROOT = './COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset'
BATCH_SIZE = 128
EPOCHS_PRETRAIN = 300
EPOCHS_FINETUNE = 150
IMAGE_SIZE = 224
DEVICE = device
```

**4. Low Memory (8GB GPU)**
```python
DATA_ROOT = './COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset'
BATCH_SIZE = 16
EPOCHS_PRETRAIN = 100
EPOCHS_FINETUNE = 50
IMAGE_SIZE = 128
DEVICE = device
```

### Key Parameters Explained

| Parameter | Description | Recommended Values |
|-----------|-------------|-------------------|
| `BATCH_SIZE` | Images per batch | 16 (low memory) to 128 (high performance) |
| `EPOCHS_PRETRAIN` | Pre-training duration | 2 (test) to 300 (best results) |
| `EPOCHS_FINETUNE` | Fine-tuning duration | 2 (test) to 150 (best results) |
| `IMAGE_SIZE` | Input image size | 112 (faster) to 224 (better quality) |
| `DEVICE` | Hardware to use | 'cuda' (GPU) or 'cpu' |

---

## 🔧 Troubleshooting

### Common Issues & Solutions

#### 1. "CUDA out of memory"
**Solution:**
```python
# Reduce batch size in Cell 8
BATCH_SIZE = 16  # Try: 32 → 16 → 8

# Or reduce image size
IMAGE_SIZE = 128  # Instead of 224

# Clear cache before training
import torch
torch.cuda.empty_cache()
```

#### 2. "Kaggle authentication failed"
**Solution:**
```bash
# Check file exists and has correct permissions
ls -la ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Verify credentials are correct
cat ~/.kaggle/kaggle.json
```

#### 3. "Dataset not found"
**Solution:**
```python
# Check actual path
import os
print(os.listdir('./'))
print(os.listdir('./COVID-19_Radiography_Dataset/'))

# Update DATA_ROOT in Cell 8 to match actual location
DATA_ROOT = './COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset'
```

#### 4. "Training is too slow"
**Solution:**
```python
# Verify GPU is being used
print(f"Device: {next(model.parameters()).device}")
# Should show: cuda:0

# Enable GPU in Colab
# Runtime > Change runtime type > GPU

# Reduce dataset size for testing
EPOCHS_PRETRAIN = 10
EPOCHS_FINETUNE = 5
```

#### 5. "Loss is NaN"
**Solution:**
```python
# Reduce learning rate
LEARNING_RATE = 0.001  # Instead of 0.03

# Add gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

#### 6. "Model not improving"
**Solution:**
- Increase training epochs
- Check learning rate (try 0.01, 0.03, 0.05)
- Verify data loading is correct
- Ensure GPU is being used

#### 7. "Low accuracy (<70%)"
**Solutions:**
- Train for more epochs (200-300 pre-training)
- Use larger batch size if possible
- Increase labeled data percentage
- Try larger backbone (ResNet-50)

### Diagnostic Commands

```bash
# Check GPU
nvidia-smi

# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Check disk space
df -h

# Check memory
free -h

# List dataset files
ls -lh COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset/*/images/ | head
```

---

## 📈 Expected Results

### Performance Metrics (Standard Configuration)

| Metric | Expected Range |
|--------|----------------|
| **Accuracy** | 85-95% |
| **Precision** | 0.85-0.95 |
| **Recall** | 0.85-0.95 |
| **F1-Score** | 0.85-0.95 |
| **Training Time** | 1-2 hours (GPU) |

### Output Files

**Checkpoints:**
- `moco_epoch_50.pth` - Intermediate checkpoints
- `moco_epoch_100.pth` - After pre-training
- `moco_final.pth` - Final pre-trained model
- `best_classifier.pth` - Best fine-tuned classifier

**Visualizations:**
- `training_loss.png` - Pre-training loss curve
- `finetuning_curves.png` - Training/validation metrics
- `tsne_embeddings.png` - Feature space visualization
- `confusion_matrix.png` - Classification confusion matrix
- Grad-CAM attention maps (displayed in notebook)

### Timeline

| Phase | GPU Time | CPU Time |
|-------|----------|----------|
| Setup & Download | 5-10 min | 5-10 min |
| Pre-training (100 epochs) | 1-2 hours | 10-20 hours |
| Fine-tuning (50 epochs) | 15-30 min | 2-4 hours |
| Evaluation | 5 min | 15 min |
| **Total** | **~2 hours** | **~15-25 hours** |

---

## 🔮 Using Trained Model

### Making Predictions on New Images

**Step 1: Save this as `inference.py`**
```python
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

class LinearClassifier(nn.Module):
    def __init__(self, encoder, num_classes=4):
        super().__init__()
        self.encoder = encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.fc = nn.Linear(512, num_classes)
    
    def forward(self, x):
        with torch.no_grad():
            features = self.encoder(x)
        return self.fc(features)

def load_model(model_path='best_classifier.pth', device='cuda'):
    encoder = models.resnet18(pretrained=False)
    encoder.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    encoder.fc = nn.Identity()
    
    model = LinearClassifier(encoder, num_classes=4)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    return model

def predict(model, image_path, device='cuda'):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])
    
    image = Image.open(image_path).convert('L')
    tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    classes = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    return classes[predicted.item()], confidence.item(), probabilities.cpu().numpy()[0]

# Usage
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = load_model('best_classifier.pth', device)
prediction, confidence, probs = predict(model, 'test_xray.png', device)

print(f"Prediction: {prediction}")
print(f"Confidence: {confidence:.2%}")
for name, prob in zip(['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia'], probs):
    print(f"  {name}: {prob:.2%}")
```

**Step 2: Run Inference**
```bash
python inference.py
```

### Batch Processing
```python
image_paths = ['xray1.png', 'xray2.png', 'xray3.png']
for img_path in image_paths:
    pred, conf, _ = predict(model, img_path, device)
    print(f"{img_path}: {pred} ({conf:.2%})")
```

---

## 📚 Project Details

### Architecture Overview

**MoCo (Momentum Contrast):**
```
Input X-ray → Two Augmented Views
                ↓           ↓
        Query Encoder  Key Encoder (Momentum)
                ↓           ↓
           Query Features  Key Features
                ↓           ↓
           Contrastive Loss (InfoNCE)
```

**Components:**
- **Backbone**: ResNet-18 (modified for grayscale)
- **Feature Dimension**: 128
- **Queue Size**: 4,096 negatives
- **Momentum**: 0.999
- **Temperature**: 0.07

### Training Approach

**Phase 1: Self-Supervised Pre-training**
1. Load unlabeled images (80% of dataset)
2. Create two augmented views per image
3. Encode views with query and momentum encoders
4. Maximize agreement between positive pairs
5. Minimize agreement with queue negatives
6. Update encoders

**Phase 2: Supervised Fine-tuning**
1. Freeze pre-trained encoder
2. Add linear classifier (512 → 4 classes)
3. Train on labeled data (20% of dataset)
4. Use cross-entropy loss
5. Evaluate on validation set

**Phase 3: Evaluation**
1. Test on held-out test set
2. Calculate metrics (accuracy, precision, recall, F1)
3. Generate confusion matrix
4. Visualize embeddings with t-SNE
5. Show attention with Grad-CAM

### Data Augmentation

Medical-specific augmentations:
- Random rotation: ±15° (limited to preserve anatomy)
- Random resized crop: 80-100%
- Horizontal flip: 50% probability
- Gaussian blur: 30% probability
- Normalization: μ=0.485, σ=0.229

### Dataset Statistics

| Class | Images | Percentage |
|-------|--------|------------|
| COVID | ~3,616 | 17% |
| Lung Opacity | ~6,012 | 28% |
| Normal | ~10,192 | 48% |
| Viral Pneumonia | ~1,345 | 7% |
| **Total** | **~21,165** | **100%** |

**Split:**
- Unlabeled (80%): 16,932 images for pre-training
- Labeled (20%): 4,233 images split into:
  - Train (60%): 2,539 images
  - Validation (20%): 847 images
  - Test (20%): 847 images

---

## 🎯 Performance Tips

### Speed Up Training
- Increase `BATCH_SIZE` (if GPU allows)
- Reduce `IMAGE_SIZE` (128 instead of 224)
- Use fewer epochs for testing
- Ensure GPU is enabled and used

### Improve Accuracy
- Increase `EPOCHS_PRETRAIN` (200-300)
- Increase `EPOCHS_FINETUNE` (100-150)
- Use larger `BATCH_SIZE`
- Try larger backbone (ResNet-50)
- Increase labeled data percentage

### Reduce Memory
- Decrease `BATCH_SIZE` (16 or 8)
- Reduce `IMAGE_SIZE` (128)
- Use smaller model (ResNet-18)
- Set `NUM_WORKERS = 0` in DataLoader

---

## ⚠️ Important Notes

### Medical Disclaimer
**This model is for research and educational purposes only.**
- NOT FDA approved
- NOT for clinical diagnosis
- NOT a substitute for professional medical advice
- Results must be validated by qualified professionals

### Security Warning
**Never commit Kaggle credentials to repositories!**
- Use environment variables or secrets manager
- The notebook contains hardcoded credentials in Cell 9
- Replace with secure method before sharing

### Dataset License
- Check COVID-19 Radiography Database terms
- Cite appropriately in publications
- Respect data usage restrictions

---

## 📖 References

**Papers:**
1. He, K., et al. "Momentum Contrast for Unsupervised Visual Representation Learning." CVPR 2020.
2. Chen, X., et al. "Improved Baselines with Momentum Contrastive Learning." arXiv 2020.
3. Selvaraju, R. R., et al. "Grad-CAM: Visual Explanations from Deep Networks." ICCV 2017.

**Dataset:**
- Tawsifur Rahman, et al. "COVID-19 Radiography Database." Kaggle 2021.

**Tools:**
- PyTorch: https://pytorch.org
- Kaggle API: https://github.com/Kaggle/kaggle-api

---

## 👥 Team Members

- Gireesh Kumar Surampalli
- Yashwanth Sai Arukuti
- Anirudh Rao Gulbarga
- Ravi Teja Mellacheruvu

---

## 📞 Support

**For Issues:**
1. Check [Troubleshooting](#-troubleshooting) section
2. Verify [Requirements](#-requirements) are met
3. Review error messages carefully
4. Try [Quick Test](#quick-configurations) configuration first

**Common Questions:**
- Q: How long does training take?
  - A: 1-2 hours on GPU, 10-20 hours on CPU (full training)

- Q: Can I use CPU only?
  - A: Yes, but very slow. Use reduced epochs for testing.

- Q: What accuracy should I expect?
  - A: 85-95% with default settings (100 pre-train, 50 fine-tune epochs)

- Q: How do I reduce memory usage?
  - A: Decrease BATCH_SIZE to 16 or 8, reduce IMAGE_SIZE to 128

---

**Version**: 1.0  
**Last Updated**: November 2025  
**Status**: Complete and ready for execution

---

## 📝 Quick Command Reference

```bash
# Install dependencies
pip install torch torchvision numpy matplotlib seaborn scikit-learn tqdm pandas pillow kaggle jupyter

# Setup Kaggle (Linux/Mac)
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Check GPU
python -c "import torch; print(torch.cuda.is_available())"

# Start Jupyter
jupyter notebook moco_medical_imaging.ipynb

# Run inference (after training)
python inference.py --image test_xray.png
```

---

**Ready to start? Follow the [Quick Start](#-quick-start) section above! 🚀**
