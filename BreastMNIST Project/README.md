# BreastMNIST Explainable Breast Ultrasound Classification

## Reproducibility

The experiments are implemented in `main.ipynb`. There is no separate
`experiments.py` script in this repository. To reproduce the workflow:

1.  Clone or download the repository.
2.  Install the Python dependencies listed below.
3.  Open `main.ipynb` in Jupyter Notebook, JupyterLab or Google Colab.
4.  Run the notebook cells from top to bottom. The notebook downloads
    the official BreastMNIST dataset through MedMNIST if it is not
    already present in `data/`.
5.  The notebook trains the baseline CNN and ResNet18, evaluates both
    models on the official test split, generates Grad-CAM examples and
    saves configuration, metrics, figures and model checkpoints.

``` bash
pip install torch torchvision medmnist scikit-learn numpy pandas matplotlib seaborn pyyaml
```

The recorded run used Python 3.13.16, PyTorch 2.14.1+cu130 and MedMNIST
3.0.2 on an NVIDIA Tesla T4 GPU. A compatible PyTorch build should be
installed for the available hardware the CUDA-specific build above may
not be suitable for every computer.

The random seed is set to `42` for Python, NumPy and PyTorch. cuDNN
deterministic mode is enabled and benchmarking is disabled. Exact
bit-for-bit reproducibility may still depend on the hardware, drivers
and library versions.

Main files produced by the notebook include:

-   `results/metrics.csv` -- test metrics for the baseline and proposed
    model.
-   `results/experiment_metadata.json` -- recorded dataset, training,
    software and experiment information.
-   `results/*history.csv` -- training and validation histories.
-   `results/confusion_matrices.png` and `results/roc_curve.png` --
    evaluation figures.
-   `results/gradcam_examples.png` and `results/gradcam/` -- selected
    Grad-CAM visualisations.
-   `models/` -- saved PyTorch model state dictionaries.
-   `config.yaml` -- experiment configuration.

## 1. Introduction

### Problem and research question

Medical image classification can help the analysis of medical images
deliver harmful results but models must be assessed carefully since they can give incorrect predictions have serious consequences. This project encompasses the research of binary. To classify breast ultrasound images with the BreastMNISTdataset It is comparison of a convolutional neural network (CNN) model trained at custom and the basic CNN model.
Adapted from scratch with an ImageNet-pretrained ResNet18 adapted by transfer
learning. For image regions that are important for the image classification Grad-CAM is used to visualise these Make predictions to selected ResNet18 predictions.



The research question is:

Does an ImageNet-pretrained ResNet18 adapted to BreastMNIST achieve
better classification performance than a custom CNN baseline, and can
Grad-CAM provide visual explanations for selected predictions

### Dataset

In this project, the BreastMNIST data set in MedMNIST is used. The dataset
It includes 780 images of breasts at low-resolution. The original three
categories are reduced to binary task class `0` means malignant and class `1` means healthy.Class `1` is a class of normal and benign pictures. The official split contains 546 training images 78 validation images and 156 test images.

### Baseline and proposed approach

The baseline model is custom CNNs trained from scratch. It provides a
Self-supervised learning for task-specific reference model. The proposed
The presented approach is ResNet18 initialized with ImageNet checkpoints.
Classifier-head training and fine-tuning of the final
residual block and classification layer.

The custom CNN is an appropriate baseline because it tests whether
The features learned by a comparatively simple model can be useful for the same
training data. ResNet18 offers comparison based on transfer learning. its
pretrained feature representations may be beneficial when the target
The size of the dataset is relatively small.

### Hypothesis

The initial expectation was that ResNet18 transfer learning would
outperform custom CNN because its ImageNet-pretrained feature
extractor provides an established visual representation that can be
adapted to the smaller BreastMNIST dataset. This is an experimental
hypothesis not an assumption that the model is clinically reliable.


## 2. Methodology

### Dataset preparation and preprocessing

The official MedMNIST train, validate and test splits are utilized
Without shuffling or mixing the pictures with a mixing or between splits.

The image is resized from the provided 28 × 28 grayscale image to
224 × 224 pixels. Grayscale images are converted to three channels so
They can be fed into ResNet18 training transform is a random
A maximum of 10° rotation validation and test transforms do not
apply random augmentation. All of the images are transformed into tensors
normalised with ImageNet channel statistics:


-   Mean: `(0.485, 0.456, 0.406)`
-   Standard deviation: `(0.229, 0.224, 0.225)`

Class count for training split is used for calculating the class
weights. The Weighted Cross-Entropy Loss minimizes the effect of
the imbalance of the classes in the training period. Validation and test labels are not required used to calculate the class weights.

### Baseline model: custom CNN

The initial CNN has three convolutional layers and 32, 64 and 128
output channels. Each conv layer is followed by batch normalisation and ReLU activation. In the first after max pooling is performed two convolutional blocks and adaptive average averaging the number of channels to
feature maps to fixed-size representation.

The classification head uses dropout with probability `0.30` and fully connected layer with
two outputs.

The reference is this model, which was trained from scratch
which the transfer-learning model is compared.

### Proposed model: ResNet18 transfer learning

The proposed architecture is ResNet18 with ImageNet pre-trained weights. The
original final fully connected layer is replaced by two output
classification layer.

Training has two stages:

1.  **Head training:** the ResNet18 backbone is frozen and only the new
    fully connected classification layer is trained. The configured
    maximum is 8 epochs, with learning rate `0.001`.
2.  **Fine-tuning:** the `layer4` block and final fully connected layer
    are unfrozen and trained. The configured maximum is 12 epochs with
    learning rate `0.0001`. The recorded run completed 8 epochs in this
    stage.

Layer normalisation layers are frozen during evaluation. This
helps prevent their running statistics from changing when their
The associated parameters are set to be frozen.

### Optimisation and training control

Both models use weighted cross-entropy loss and AdamW optimisation with
weight decay `0.0001`. A `ReduceLROnPlateau` scheduler monitors
validation loss and reduces the learning rate by a factor of `0.5` after
two epochs without improvement. Early stopping is used to limit training
when validation loss does not improve.

Grad-CAM is applied to the final ResNet18 convolutional block,
`layer4[-1]`. The notebook selects two correctly classified and two
incorrectly classified test examples and generates heatmaps and
overlays. These visualisations are used for qualitative inspection; they
do not establish that the model relies on medically valid features.

## 3. Experimental Setup

### Hardware and software

The recorded experiment reports the following environment:

  Component                 Recorded environment
  ------------------------- ----------------------
  GPU                       NVIDIA Tesla T4
  Python                    3.13.16
  PyTorch                   2.14.1+cu130
  MedMNIST                  3.0.2
  Deep-learning framework   PyTorch
  Experiment interface      Jupyter Notebook

The notebook also uses torchvision, NumPy, pandas, scikit-learn,
Matplotlib, Seaborn and PyYAML.

### Dataset splits

  Split          Number of images
  ------------ ------------------
  Training                    546
  Validation                   78
  Test                        156
  **Total**               **780**

The official split is retained. Training uses shuffled batches;
validation and test loaders do not shuffle the data.

### Training configuration and hyperparameters

  -------------------------------------------------------------------------
  Setting                  Custom CNN      ResNet18 head           ResNet18
                                                                fine-tuning
  ---------------- ------------------ ------------------ ------------------
  Maximum epochs                   20                  8                 12

  Learning rate                 0.001              0.001             0.0001

  Early-stopping                    5                  3                  4
  patience                                               

  Trainable        All CNN parameters        Final fully  `layer4` and `fc`
  parameters                             connected layer 

  Optimiser                     AdamW              AdamW              AdamW

  Weight decay                 0.0001             0.0001             0.0001
  -------------------------------------------------------------------------

Shared settings are batch size `32`, weighted cross-entropy loss and
`ReduceLROnPlateau` with factor `0.5` and patience `2`. The recorded run
completed 20 baseline epochs 8 head-training epochs and 8 fine-tuning
epochs.

### Hyperparameter selection procedure

The recorded notebook does not perform a grid search or
cross-validation over alternative learning rates. The learning rates and
epoch limits shown above are fixed experimental settings. During
training, validation loss is monitored by the learning-rate scheduler
and early-stopping procedure and the best model state is retained
according to validation loss.

Consequently, the learning rates should be described selected
configuration values, not as values proven optimal by grid search. A
further experiment could compare learning rates such as `0.01`, `0.001`
and `0.0001` using validation performance only. The test set must remain
reserved for final evaluation and must not be used to select
hyperparameters.

### Evaluation metrics

Both models are evaluated on the same held-out test split using
accuracy, macro-averaged precision, macro-averaged recall,
macro-averaged F1-score and ROC-AUC. Confusion matrices, classification
reports and ROC curve are also generated.

The notebook calculates ROC-AUC using the probability for class `1`
which is labelled normal, benign in the dataset mapping. The
reported ROC-AUC therefore treats normal/benign as the positive class.
Any ROC plot or written interpretation should state this class
definition. If malignant is instead treated as the positive class the
binary target and probability column must both be changed consistently.

## 4. Results and Discussion

### Test-set results

The following are the recorded results from `results/metrics.csv` and
`results/experiment_metadata.json`. Percentages are shown for
readability; ROC-AUC is also expressed as a percentage.

  Metric              Custom CNN baseline   ResNet18 transfer learning
  ----------------- --------------------- ----------------------------
  Accuracy                         71.79%                   **82.05%**
  Macro precision                  69.15%                   **77.28%**
  Macro recall                     73.93%                   **76.44%**
  Macro F1-score                   69.11%                   **76.84%**
  ROC-AUC\*                        79.55%                   **85.69%**

`*` ROC-AUC uses class `1` normal, benign as the positive class in the
recorded notebook.

### Comparison and interpretation

ResNet18 yielded better test results than custom CNN on all
five reported metrics. Its accuracy was 82.05%, compared with 71.79% for
the baseline an increase of about 10.26 percentage points.
Macro precision, macro recall and macro F1-score were greater for
ResNet18. The recorded ROC-AUC went up from 79.55% to 85.69%.

These results support the project hypothesis for this particular
experiment ImageNet-pretrained ResNet18 was better than the
custom CNN on the BreastMNIST test split. A possible way to explain this is that
that pretraining provides useful visual feature representations while
crossing over the top layers of the network fine-tuning translates them to the desired job. the results of this experiment cannot prove why this occurred or
If it will generalise to other data sets.

### Class-level consideration and medical relevance

The notebook ResNet18 classification report gives malignant-class
a preciseness of about `0.68` and a recall of about `0.64`,
Using 42 malignant test examples. The recall indicates that some
malignant examples were not identified by the model. This is a critical
In a medical screening setting, false negatives could lead to;
serious consequences. The overall accuracy and macro metrics should
should not be construed as proof that the model is safe for
clinical use.

Further evaluation should include assessment of malignant sensitivity and false-negative For cases, to select a threshold from validation data and validate confidence calibration and performance on external data that is not connected or dependent on each other. The operating threshold
should not be selected using the test set.

### Explainability results

Grad-CAM was generated from `layer4[-1]` for two correctly classified
and two incorrectly classified test examples. The resulting heatmaps and
overlays are saved in `results/gradcam_examples.png` and the
`results/gradcam/` directory. The examples allow visual inspection of
regions associated with the model predictions.

Grad-CAM is qualitative explanation technique. Highlighted regions do
not prove causal reasoning clinical relevance or correctness of a
prediction. The heatmaps should be interpreted alongside the original
images and prediction outcomes.

### Limitations

-   The dataset is small 780 images in total and 156 in the test split.
-   The test split contains only 42 malignant examples, so
    class-specific estimates may be uncertain.
-   The dataset is imbalanced, with more normal/benign than malignant
    images.
-   Resizing 28 × 28 images to 224 × 224 changes their dimensions but
    does not recover detail absent from the low-resolution source.
-   Only one recorded random seed and the official split are reported;
    repeated-seed experiments would help assess variability.
-   The recorded work does not include a systematic grid search or
    cross-validation for hyperparameter selection.
-   Grad-CAM provides visual attribution maps not clinical validation.
-   No external dataset prospective study or clinician evaluation is
    included.

## 5. Conclusion

This project created and tested an explainable binary breast ultrasound image-classification workflow utilizing BreastMNIST. A custom CNN
an error rate of 0.12 was used as the baseline for trained from scratch.
A pre-trained ResNet18 was adapted using the pre-trained classifier-head of ImageNet training and fine-tuning. Both models were tested on the official
test split, which was examined using Grad-CAM on selected ResNet18
predictions.

The recorded experiment shows that ResNet18 is better than the custom CNN on
accuracy, precision, recall, macro F1-score and macro ROC-AUC The
results support initial hypothesis that transfer learning can
improve the performance on the chosen CNN baseline on this dataset
experimental setup.

The results have to be interpreted with caution. The malignant-class recall
was small with both the dataset and test split being approximately 0.64.
There was no hyperparameter search nor external validation conducted. This project does not strive for commercialization.

A clinically proven system of diagnostics. Future research should consist of
validation-based hyperparameter comparisons, repeated-seed experiments,
sensitivity and threshold analysis, probability calibration external
Zest testing and evaluation by skilled medical practitioners.

## Repository structure

``` text
BreastMNIST_Project/
├── data/
    └── breastmnist.npz
├── models/
│   ├── breastmnist_42_baseline_cnn.pth
│   ├── breastmnist_42_resnet18_head.pth
│   └── breastmnist_42_resnet18_finetuned.pth
├── results/
│   ├── gradcam/
│   ├── baseline_cnn_history.csv
│   ├── class_distribution.png
│   ├── confusion_matrices.png
│   ├── experiment_metadata.json
│   ├── gradcam_examples.png
│   ├── gradcam_selected_examples.csv
│   ├── metrics.csv
│   ├── resnet18_finetuned_history.csv
│   ├── resnet18_head_history.csv
│   ├── roc_curve.png
│   ├── sample_images.png
│   ├── baseline_training.png
│   └── resnet_finetuning.png
├── config.yaml
└── main.ipynb
```

The `.pth` files are trained PyTorch state dictionaries saved by the
notebook. To load a checkpoint, first recreate the matching model
architecture and then load its state dictionary.

## References

1.  Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H.
    and Ni, B. (2023). *MedMNIST v2 -- A large-scale lightweight
    benchmark for 2D and 3D biomedical image classification*. Scientific
    Data.
2.  Yang, J., Shi, R. and Ni, B. (2021). *MedMNIST Classification
    Decathlon: A Lightweight AutoML Benchmark for Medical Image
    Analysis*. IEEE International Symposium on Biomedical Imaging
    (ISBI).
3.  MedMNIST. Available at: https://medmnist.com/
4.  He, K., Zhang, X., Ren, S. and Sun, J. (2016). *Deep Residual
    Learning for Image Recognition*. Proceedings of the IEEE Conference
    on Computer Vision and Pattern Recognition.
5.  Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from
    Deep Networks via Gradient-Based Localization*. Proceedings of the
    IEEE International Conference on Computer Vision.
