# Person Detection with Transfer Learning (MobileNet)

This repository presents a **binary image classification** project for **person presence detection**.  
The pipeline was developed with **TensorFlow/Keras** and uses **Transfer Learning with MobileNet**, followed by a **fine-tuning** stage.

The project was organized as a notebook and covers the full workflow, including **dataset download**, **data inspection and balancing**, **model training**, **evaluation with additional metrics**, and a **more rigorous methodological revision** in the EXTRA section.

---

## Objective

Build a classifier capable of distinguishing between two classes:

- **0** → image **without a person**
- **1** → image **with a person**

The main goal is to explore a practical computer vision approach using a pre-trained architecture, reducing computational cost and speeding up model convergence.

---

## Project overview

The notebook is organized into blocks that follow a progressive workflow:

1. **Import dependencies and helper functions**
2. **Download and inspect the dataset**
3. **Preprocessing and data augmentation**
4. **Generate training data**
5. **Class balancing**
6. **Train/test split**
7. **Build the MobileNet-based model**
8. **Initial training**
9. **Fine-tuning**
10. **Qualitative and quantitative evaluation**
11. **EXTRA section with a methodologically corrected evaluation**

---

## Dataset

The notebook works with a folder-structured dataset in the following format:

```text
kaggle-human-detection-dataset/
├── 0/
└── 1/
```

Observed distribution in the notebook:

- **Class 0:** 362 images
- **Class 1:** 559 images
- **Total:** 921 images

The dataset is downloaded automatically inside the notebook using `gdown`, from a compressed file.

---

## Model architecture

The backbone is **MobileNet pre-trained on ImageNet**, configured with:

- `include_top=False`
- input shape of **128 x 128 x 3**
- **ImageNet** pre-trained weights

On top of the backbone, the classifier includes:

- `GlobalAveragePooling2D`
- `Dense(128, activation="relu")`
- `Dropout(0.3)`
- `Dense(1, activation="sigmoid")`

This setup allows the project to reuse visual features already learned by MobileNet and adapt them to the specific task of person detection.

---

## Training strategy

### Initial stage
In the first phase, the MobileNet backbone is kept **frozen**, and only the classification head is trained.

### Fine-tuning
After initial training, the backbone is **unfrozen** and the model is recompiled for fine-tuning with a lower learning rate.

---

## Preprocessing and augmentation

Images are resized to **128 x 128** and normalized to the **[0, 1]** range.

The notebook applies augmentation with:

- rotation
- horizontal shift
- vertical shift
- shear
- horizontal flip

---

## Main results

### 1) Original notebook result
The original notebook reported very high metrics after fine-tuning. However, the project itself acknowledges that these numbers were **probably overestimated**, because data generation/augmentation and balancing were applied **before the train/test split**.

This can cause **information leakage** between the sets, making the evaluation overly optimistic.

### 2) Methodologically corrected result (EXTRA section)
The EXTRA section reorganizes the pipeline in a more appropriate way:

- performs the **split first**
- applies **augmentation only to the training set**
- uses **class_weight** instead of artificially duplicating images
- adds **EarlyStopping**
- adds **ReduceLROnPlateau**
- saves and reloads the **best checkpoint**

#### Corrected result — base model
- **Test accuracy:** ~**84%**

Summary report:
- **No-person class (0):** precision 0.78, recall 0.82
- **Person class (1):** precision 0.88, recall 0.85

#### Corrected result — fine-tuning
- **Test accuracy:** ~**86%**

Summary report:
- **No-person class (0):** precision 0.78, recall 0.89
- **Person class (1):** precision 0.92, recall 0.84

### Interpretation
Fine-tuning produced a **small but consistent improvement** under the more rigorous evaluation.  
The main gain occurred in the **precision of the “person” class**, suggesting fewer false positives, with a small recall trade-off.

---

## Important methodological note

One of the most interesting aspects of this notebook is that it does not simply train a model; it also **discusses a limitation of the initial pipeline**.

The EXTRA section works as a **critical revision of the experiment**, showing that:

- high metrics do not always mean good generalization;
- the correct order between **split** and **augmentation** matters;
- using **class_weight** may be more appropriate than replicating images;
- the final evaluation should always prioritize a more realistic scenario.

This adds value to the project because it demonstrates concern for **good machine learning practices**, not just metric maximization.

---

## How to run

### Option 1 — Google Colab
This notebook was clearly structured to run well on **Google Colab**.

Recommended steps:

1. Open the notebook in Colab
2. Run the cells in order
3. Wait for the dataset download and extraction
4. Run the initial training
5. Run the EXTRA section for the most reliable evaluation

### Option 2 — Local environment
It can also run locally, as long as the required dependencies are installed and the environment supports TensorFlow.

---

## Main dependencies

The notebook mainly uses:

- `python`
- `numpy`
- `tensorflow`
- `matplotlib`
- `Pillow`
- `scikit-learn`
- `pandas`
- `gdown`

Example installation:

```bash
pip install numpy tensorflow matplotlib pillow scikit-learn pandas gdown
```

---

## Suggested repository structure

A simple organization for this project could be:

```text
.
├── Recon_Pessoas.ipynb
├── README.md
└── assets/                # optional: images, charts, and examples
```

---

## Possible future improvements

- export the final trained model for inference
- create a separate script for prediction on new images
- add support for real-time webcam/video inference
- experiment with architectures such as **MobileNetV2**, **EfficientNet**, or **ResNet**
- include additional threshold-based metrics
- generate an ROC curve and sensitivity/specificity analysis
- turn the notebook into a modular pipeline (`src/`, `train.py`, `predict.py`)

---

## Conclusion

This project demonstrates a practical application of **computer vision with transfer learning** for person detection in images.  
Beyond model training itself, the work stands out for documenting an **important methodological correction**, making the experiment more reliable and technically stronger.

From a portfolio perspective, the project is interesting because it highlights:

- use of a pre-trained architecture
- training pipeline with fine-tuning
- evaluation with classification metrics
- critical thinking about experimental validity

---

## Note

For portfolio or GitHub presentation purposes, the **EXTRA section** should be considered the main performance reference, as it represents the most rigorous evaluation and is closer to a real generalization scenario.
