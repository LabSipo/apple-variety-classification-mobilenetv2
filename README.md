# Apple Variety Classification using MobileNetV2

## Project Overview
A deep learning computer vision project for classifying **8 apple varieties** from visual fruit characteristics using **MobileNetV2** transfer learning, selective layer fine-tuning, and **Grad-CAM** visual interpretability in TensorFlow/Keras.

## Background
Manual sorting and visual identification of apple cultivars can be time-consuming and prone to inconsistency, especially across visually similar red varieties. Lightweight convolutional architectures such as MobileNetV2 enable accurate automated classification while maintaining an efficient parameter footprint suitable for practical deployment.

## Objectives
- Build an automated image classification pipeline covering 8 distinct apple varieties.
- Apply transfer learning with ImageNet-pretrained `MobileNetV2` and a regularized custom classification head.
- Fine-tune the upper feature-extraction layers to adapt to apple-specific color and texture patterns.
- Evaluate generalization on a held-out test set and interpret model predictions using Grad-CAM heatmaps.

## Dataset
The dataset contains **3,676 apple images** organized into pre-split `New_Train`, `New_Val`, and `New_Test` directories across **8 balanced classes**:

| Class | Train | Validation | Test |
|---|---|---|---|
| Apple Braeburn | 321 | 69 | 68 |
| Apple Crimson Snow | 322 | 69 | 69 |
| Apple Golden | 322 | 69 | 69 |
| Apple Granny Smith | 322 | 69 | 69 |
| Apple Pink Lady | 322 | 69 | 69 |
| Apple Red | 322 | 69 | 69 |
| Apple Red Delicious | 322 | 69 | 69 |
| Apple Red Yellow | 321 | 69 | 68 |
| **Total** | **2,574** | **552** | **550** |

*Note: Image data was mounted via Kaggle input (`/kaggle/input/...`) and is not stored in this repository.*

## Tools & Technologies
- **Language:** Python 3
- **Deep Learning:** TensorFlow / Keras (`MobileNetV2`)
- **Data & Metrics:** NumPy, Pandas, Scikit-learn
- **Image Processing & Visualization:** OpenCV, Matplotlib, Seaborn
- **Environment:** Kaggle Notebook

## Methodology
1. **Data Augmentation (`ImageDataGenerator`):** Applied rescaling (`1./255`), random rotation (up to 30°), width/height shifts (`0.2`), shear (`0.2`), zoom (`0.2`), horizontal flipping, brightness adjustment (`[0.8, 1.2]`), and channel shifting (`100`) on training images (`224 x 224`, batch size `32`). Validation and test sets used rescaling only.
2. **Model Architecture:**
   - **Base Model:** `MobileNetV2` (`weights="imagenet"`, `include_top=False`, input `224x224x3`) — `2,423,496` total parameters.
   - **Custom Head:** `GlobalAveragePooling2D` -> `Dropout(0.5)` -> `Dense(128, L2=1e-4)` -> `BatchNormalization` -> `ReLU` -> `Dropout(0.3)` -> `Dense(8, softmax)`.
3. **Fine-Tuning Strategy:** Unfroze the last 30 layers (excluding `BatchNormalization` layers, which remained frozen) and trained for **100 epochs** using `Adam(lr=1e-4)`, `CategoricalCrossentropy(label_smoothing=0.1)`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
4. **Explainability:** Generated **Grad-CAM** overlays from the `Conv_1` feature map to inspect which regions of the fruit drove predictions.

## Results & Evaluation
- **Validation Performance (100 Epochs):**
  - Peak Validation Accuracy: **99.09%** (`0.9909`, Epoch 23, `val_loss = 0.5231`)
  - Final Epoch (Epoch 100): Training Accuracy `98.45%`, Validation Accuracy **98.91%** (`val_loss = 0.5221`)
- **Held-Out Test Set Evaluation (550 Images):**
  - **Overall Test Accuracy:** **94%** (`0.94`)
  - **Macro / Weighted F1-Score:** **0.94**
  - Perfect `1.00` F1-score achieved on **Apple Golden** and **Apple Granny Smith**; `0.99` on **Apple Red Delicious**; most misclassifications occurred between visually similar red varieties (`Apple Red` vs. `Apple Braeburn`).

## Visualization

### Training & Validation Curves (100 Epochs)
![Training History](assets/training_history.png)

### Test Set Confusion Matrix (n = 550)
![Confusion Matrix](assets/confusion_matrix.png)

### Grad-CAM Visual Explanation (Apple Red Delicious)
![Grad-CAM Overlay](assets/gradcam_red_delicious.png)

## Installation & Usage
```bash
git clone https://github.com/LabSipo/apple-variety-classification-mobilenetv2.git
cd apple-variety-classification-mobilenetv2
pip install -r requirements.txt
jupyter notebook notebooks/apple_variety_mobilenetv2.ipynb
```
Ensure your dataset follows the `New_Train/`, `New_Val/`, and `New_Test/` folder structure (or run directly in Kaggle with the dataset attached).

## Conclusion
Fine-tuning the upper 30 layers of `MobileNetV2` with label smoothing and data augmentation achieved **99.09% peak validation accuracy** and **94% accuracy on the unseen 550-image test set**. Grad-CAM visualizations confirm that the model focuses on apple skin color, texture, and shape cues rather than background artifacts.
