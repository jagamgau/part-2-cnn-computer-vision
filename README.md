# Surface Defect Classification with CNNs

This project builds and trains a Convolutional Neural Network (CNN) to classify surface images into four defect categories: **dent**, **normal**, **scratch**, and **stain**. The pipeline covers dataset loading, preprocessing, CNN model creation, training, evaluation, and explanations of key CNN concepts plus a real-world business use case.

## 0. Dataset

Dataset used in this project:

> **Dataset link:** https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

The dataset contains RGB images of surfaces labeled into four classes:

- `dent`
- `normal`
- `scratch`
- `stain`

Images are stored in subfolders by class. Each image is resized to **96 × 96** pixels for model input. The labels and file paths are loaded into a pandas DataFrame for preprocessing and splitting.

## 1. Requirements

This project was developed and tested with Python 3.x and the following main packages:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- Pillow
- tensorflow

You can install them with:

```bash
pip install -r requirements.txt
```

---

## 2. Data Preprocessing (Task 3)

The preprocessing pipeline performs the following steps:

- **Resizing**: All images are resized to a fixed size of **96 × 96** pixels to match the CNN input shape.
- **Normalization**: Pixel values are scaled from `[0, 255]` to `[0, 1]` by dividing by 255 to stabilize and speed up training.
- **Train/validation/test split**:
  - ~70% training set (336 images)
  - ~15% validation set (72 images)
  - ~15% test set (72 images)
  The split is **stratified** so each subset has a similar class distribution.
- **Data augmentation** (training set only):
  - Small random rotations
  - Horizontal and vertical shifts
  - Horizontal flips

A data generator is used to load images from disk, apply normalization and augmentation, and generate mini-batches during training.

## 3. CNN Model Architecture (Task 4)

A CNN is built using TensorFlow/Keras with the following structure:

1. **Input**: Images of shape `(96, 96, 3)` (height, width, RGB channels).
2. **Convolution + ReLU + Pooling blocks**:
   - Conv2D with 32 filters, kernel size 3×3, ReLU activation, same padding
   - MaxPooling2D with pool size 2×2
   - Conv2D with 64 filters, kernel size 3×3, ReLU activation, same padding
   - MaxPooling2D with pool size 2×2
   - Conv2D with 128 filters, kernel size 3×3, ReLU activation, same padding
   - MaxPooling2D with pool size 2×2
3. **Flatten layer**: Converts the 2D feature maps into a 1D vector.
4. **Dense layers**:
   - Dense layer with 256 units and ReLU activation
   - Dropout layer (rate ~0.5) to reduce overfitting
5. **Output layer**:
   - Dense layer with 4 units (one per class)
   - Softmax activation to output class probabilities

The model is compiled with categorical cross-entropy loss, the Adam optimizer, and accuracy as the main evaluation metric.

## 4. Model Training and Evaluation (Task 5)

### Training setup

- Training data is augmented and normalized.
- Validation data is only normalized.
- The model is trained for **40 epochs** with a batch size of **32**.

### Training and validation curves

Per-epoch metrics:

- `accuracy` and `val_accuracy`
- `loss` and `val_loss`

These are plotted and saved as:

- `results/accuracy_curve.png`
- `results/loss_curve.png`

The curves show accuracy increasing and loss decreasing for both training and validation, with validation closely tracking training.

### Test performance

After training, the model is evaluated on the held‑out test set (72 images):

- **Test accuracy** ≈ `1.0`
- **Test loss** ≈ `0.0289`

On this dataset, the model correctly classifies all test images. Because the dataset is relatively small, more data or cross‑validation would be desirable in a real deployment.

### Confusion matrix

A confusion matrix is computed by comparing test predictions to true labels. The result shows:

- 18 correct predictions for each class
- 0 misclassifications overall

The confusion matrix is visualized and saved as:

- `results/confusion_matrix.png`

All non‑zero entries lie on the diagonal, consistent with perfect test accuracy.

### Sample predictions on test images

A small batch of test images is passed through the model and displayed in a 3×3 grid. Each image shows:

- The true label
- The predicted label

This visualization is saved as:

- `sample_predictions/prediction_outputs.png`

It gives concrete examples of how the model classifies images from each class.

## 5. CNN Concept Explanation (Task 6)

### What is convolution?

Convolution is an operation where a small filter (for example 3×3 pixels) slides over the image and computes a weighted sum of the pixels under it. This allows the network to detect simple patterns such as edges, corners, or textures anywhere in the image using the same filter weights. Because the same filter is reused across the image, the model has far fewer parameters and can recognize the same feature regardless of position.

### Why is pooling used?

Pooling layers reduce the size of the feature maps by summarizing small regions, such as taking the maximum value in each 2×2 block (max pooling). This makes the representation smaller and computationally cheaper, and it also makes the model more robust to small shifts or noise, because small movements of a feature do not change the pooled value very much. Pooling therefore helps prevent overfitting and allows deeper networks to be trained efficiently.

### Why is ReLU commonly used in CNNs?

ReLU (Rectified Linear Unit) is an activation function that outputs zero for negative inputs and leaves positive inputs unchanged. It is simple to compute and helps avoid vanishing gradients that can occur with sigmoid or tanh activations in deep networks. As a result, ReLU lets CNNs train faster and reach better performance, and its sparse activations (many zeros) often improve generalization.

### Why are CNNs better than regular feed‑forward networks for image data?

Fully connected feed‑forward networks connect every input pixel to every neuron, creating an enormous number of parameters for even modest image sizes and making overfitting likely. CNNs instead use local connections and weight sharing: small filters look at local regions and the same filter is reused across the entire image. This takes advantage of the spatial structure in images, is far more parameter‑efficient, and naturally builds up from low‑level edges to high‑level object features, making CNNs much better suited to image tasks.

## 6. Business Use Case Mapping (Task 7) – Manufacturing

In manufacturing, a CNN‑based computer vision system can be used for automated visual inspection of products on a production line. A camera captures images of each item, and the CNN classifies whether the surface is normal or has a defect such as a dent, scratch, or stain, similar to the classes used in this project. The system can flag or automatically remove defective parts in real time, reducing the need for manual inspection and minimizing the risk of faulty products reaching customers. This leads to higher and more consistent product quality, lower labor costs, and faster feedback to the production process when defects start to appear.