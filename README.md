# Image Classification Project

A sophisticated deep learning image classification system built with TensorFlow/Keras, featuring progressive resizing, advanced augmentation techniques, and custom loss functions.

## 📋 Project Overview

This project implements a multi-class image classification model (11 classes) using EfficientNetB4 as the backbone architecture. The training pipeline employs state-of-the-art techniques including progressive resizing, MixUp augmentation, and class-weighted loss functions to achieve optimal performance.

## 🎯 Key Features

- **Progressive Resizing Training**: Multi-stage training with increasing image resolutions (224 → 320 → 380)
- **EfficientNetB4 Architecture**: Pre-built backbone with custom dual-pooling head
- **Advanced Augmentation**:
  - MixUp augmentation for improved generalization
  - CutMix support (alternative to MixUp)
  - Traditional augmentations (rotation, shift, zoom, brightness)
- **Custom Loss Functions**:
  - Focal Loss for handling class imbalance
  - Weighted Categorical Cross-Entropy with label smoothing
- **Optimization Strategies**:
  - WarmUp Cosine learning rate schedule
  - AdamW optimizer with weight decay
  - Early stopping and model checkpointing
- **Training from Scratch**: Full end-to-end training without ImageNet pretrained weights

## 🏗️ Model Architecture

```
Input (Variable Size: 224/320/380)
    ↓
EfficientNetB4 Backbone (Trainable)
    ↓
Dual Pooling (Average + Max)
    ↓
Concatenation
    ↓
BatchNorm → Dropout(0.4) → Dense(1024) + L2
    ↓
BatchNorm → Swish Activation → Dropout(0.4)
    ↓
Dense(512) + L2 → Swish → BatchNorm → Dropout(0.3)
    ↓
Dense(11, softmax)
```

## 📊 Training Configuration

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| **Model** | EfficientNetB4 |
| **Classes** | 11 |
| **Batch Size** | 16 |
| **Validation Split** | 15% |
| **Initial LR** | 3e-4 |
| **Weight Decay** | 1e-4 |
| **Label Smoothing** | 0.1 |
| **Seed** | 42 |

### Progressive Resizing Stages

| Stage | Image Size | Epochs |
|-------|------------|--------|
| 1 | 224×224 | 8 |
| 2 | 320×320 | 35 |
| 3 | 380×380 | 40 |

**Total Training**: 83 epochs across 3 stages

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
TensorFlow 2.x
NumPy
Matplotlib
scikit-learn
gdown
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Image_classification
```

2. Install dependencies:
```bash
pip install tensorflow numpy matplotlib scikit-learn gdown
```

3. Download and prepare the dataset:
```python
# Included in the notebook
!gdown 1hZK1rshl4dJVEPkUPykU5cZs_ANyTWp-
!unzip data.zip -d ./
```

### Project Structure

```
Image_classification/
├── notebook9cd7818d2d.ipynb    # Main training notebook
├── model_validation.ipynb       # Model validation & testing notebook
├── README.md                    # This file
├── train/                       # Training data directory (11 class folders)
├── best_model.keras             # Saved best model checkpoint
└── logs/                        # TensorBoard logs
```

## 💻 Usage

### Training the Model

1. Open `notebook9cd7818d2d.ipynb` in Jupyter or VS Code
2. Run all cells sequentially
3. The model will train for 83 epochs across 3 stages
4. Best model is automatically saved to `best_model.keras`

### Model Validation

1. Open `model_validation.ipynb`
2. Load the trained model
3. Run comprehensive validation tests including:
   - Accuracy metrics on test/validation data
   - Per-class performance analysis
   - Confusion matrix visualization
   - Sample predictions with confidence scores

## 🔧 Configuration Options

You can modify these parameters in the main notebook:

```python
# Enable/Disable Features
USE_FOCAL = False        # Use Focal Loss (True) or Weighted CE (False)
USE_IMAGENET = False     # Use ImageNet pretrained weights
USE_MIXUP = True         # Enable MixUp augmentation
USE_CUTMIX = False       # Enable CutMix (alternative to MixUp)

# Training Parameters
BATCH_SIZE = 16
INITIAL_LR = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
```

## 📈 Training Features

### Learning Rate Schedule
- **WarmUp Cosine Schedule**: Gradual warmup for 5% of total steps, followed by cosine annealing
- Helps stabilize initial training and converge smoothly

### Class Imbalance Handling
- Automatic class weight computation from training data
- Applied to both Focal Loss and Weighted CE Loss
- Ensures balanced learning across all classes

### Callbacks
- **Early Stopping**: Monitors validation accuracy with patience of 12 epochs
- **Model Checkpoint**: Saves best model based on validation accuracy
- **TensorBoard**: Real-time training visualization

### Regularization
- L2 regularization on dense layers (2e-4)
- Dropout layers (0.3 - 0.4)
- Label smoothing (0.1)
- Data augmentation

## 📊 Expected Results

The model achieves competitive performance through:
- Progressive resizing for better feature learning
- MixUp augmentation for improved generalization
- Class-weighted losses for balanced predictions
- Comprehensive regularization to prevent overfitting

Training curves (loss and accuracy) are automatically plotted at the end of training.

## 🔍 Model Validation

See `model_validation.ipynb` for:
- Detailed accuracy metrics
- Confusion matrix analysis
- Per-class precision, recall, F1-score
- Visual prediction examples
- Error analysis

## 🛠️ Technical Details

### Augmentation Techniques

**MixUp**: Blends two images and their labels with a random ratio
```
mixed_image = λ * image1 + (1-λ) * image2
mixed_label = λ * label1 + (1-λ) * label2
```

**CutMix**: Replaces a region of one image with a patch from another
- Maintains more spatial information compared to MixUp

### Loss Functions

**Focal Loss**: Focuses on hard-to-classify examples
```
FL = -α(1-pt)^γ * log(pt)
```

**Weighted CE**: Applies class weights to standard cross-entropy
- With optional label smoothing for regularization

## 📝 Notes

- Trained in **float32** precision for numerical stability
- Reproducible results with fixed random seed (42)
- GPU recommended for training (83 epochs)
- Final model size depends on image resolution used

## 🤝 Contributing

Suggestions and improvements are welcome! Areas for exploration:
- Experiment with different augmentation strategies
- Try other EfficientNet variants (B0-B7)
- Test with ImageNet pretrained weights
- Implement test-time augmentation (TTA)

## 📄 License

This project is available for educational and research purposes.

## 🙏 Acknowledgments

- EfficientNet architecture by Google Brain
- TensorFlow/Keras framework
- Progressive resizing concept from fast.ai

---

**Last Updated**: February 2026
