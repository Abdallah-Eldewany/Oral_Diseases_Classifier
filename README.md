# Oral Diseases Classifier

Six-class image classification of oral conditions (calculus, caries, discoloration, gingivitis, hypodontia, ulcer) from a photo of the mouth or teeth. A CNN trained from scratch is compared with three pretrained models (MobileNetV2, ResNet50, EfficientNetB0) on the same split, and the best one is served by a small Streamlit app.

**Live app:** [oral-diseases-classifier.streamlit.app](https://oral-diseases-classifier.streamlit.app/)

## What it does
Upload a photo of the mouth or teeth and the app returns one of six classes with a confidence score, plus the probability of every class as a bar chart, so it is clear what else the model considered.

Classes: `calculus`, `caries`, `discoloration`, `gingivitis`, `hypodontia`, `ulcer`.

## Dataset
[Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) on Kaggle: 5,563 images over the six classes.

Only the original images are used for caries, ulcer and discoloration. Those three folders also ship about ten augmented copies of each original, and if copies of one image land in both train and test the score looks better than it really is. The `yolo_annotated` folder is object-detection format and is left out.

The classes are imbalanced (gingivitis 2,349 images against discoloration 183), so each class is split 70/15/15 into train/validation/test and class weights are applied during training.

## Pipeline
1. Look at the raw data and count the images per folder.
2. Build a clean folder with originals only.
3. Split each class 70/15/15.
4. Load with `image_dataset_from_directory` at 224x224, batches of 32.
5. Compute class weights for the imbalance.
6. Train a CNN from scratch (three convolution blocks, dropout, early stopping).
7. Evaluate on validation and test, then read the confusion matrix and the classification report.
8. Train MobileNetV2, ResNet50 and EfficientNetB0 with transfer learning: ImageNet weights, the base frozen, then the last 30 layers unfrozen at a smaller learning rate.
9. Compare all four on the same test images with accuracy and macro F1, and keep the best one for the app.

## Results
| Model | Parameters | Test accuracy | Macro F1 |
|---|---|---|---|
| CNN from scratch | 11.2M | 0.6750 | 0.6047 |
| MobileNetV2 | 2.3M | 0.7790 | 0.7802 |
| EfficientNetB0 | 4.0M | 0.8076 | 0.7897 |
| **ResNet50** | 23.6M | **0.8303** | **0.8457** |

Test set: 15% of the images, opened once at the end. The validation accuracy of the from-scratch CNN was 0.6859 against a 0.6750 test score, so it did not overfit the validation set.

Macro F1 is used to pick the model, not accuracy: with this much imbalance, accuracy is decided by the two large classes and a model that ignores caries and discoloration is barely punished for it.

ResNet50 is the best of the four on both numbers, and the most balanced: ulcer is completely right (40 of 40), hypodontia recall is 0.97, and it is the first model that handles discoloration well. Its weak spot is caries recall (0.52), the smallest class.

MobileNetV2 is the interesting trade: about 2.3M parameters instead of 23.6M, and 0.7790 test accuracy instead of 0.8303. If the app had to run on a weak device, that is the model to use. The app uses ResNet50.

## Files
- `Oral_Diseases_CNN_Colab.ipynb`: the full notebook (data, cleaning, split, all four models, confusion matrices, comparison)
- `app.py`: the Streamlit app
- `requirements.txt`: app dependencies

The trained model files are not stored in this repository because they are large. `resnet50_oral.keras` is attached to the [releases](../../releases) page and the app downloads it on first run.

## Run the app locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- The model was trained on a small, imbalanced dataset. Discoloration has only 183 original images, so its test result is the least stable.
- The dataset has its own labelling noise (at least one discoloration image looks like healthy teeth), and some images carry watermarks.
- The confusion is concentrated in one pair: calculus and gingivitis are mixed up in both directions. caries recall stays low for every model.
- This is a course project, not a medical tool. It must not be used for diagnosis.
