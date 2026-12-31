# MNIST Digit Recognition: Dense Network vs CNN

Individual deep learning project by **Mehmood ul Hassan Afridi** (BS Computer Science, Kohat University of Science and Technology).

## Goal
Implement and compare two neural network architectures on the MNIST handwritten digit benchmark: a fully connected (dense) network and a convolutional neural network (CNN).

## Dataset
[MNIST](https://en.wikipedia.org/wiki/MNIST_database): 60,000 training and 10,000 test images (28 × 28 grayscale, digits 0 to 9). It is a standard benchmark, so this project is intended for learning and method comparison, not novelty.

## Method
- **Preprocessing:** pixels scaled to [0, 1], images reshaped to 28 × 28 × 1, labels one-hot encoded; 10% of the training data held out for validation.
- **Dense network:** Flatten, Dense(128, ReLU), Dense(64, ReLU), Dense(10, softmax), 109,386 parameters, 10 epochs.
- **CNN:** Conv2D(32), MaxPooling, Conv2D(64), MaxPooling, Flatten, Dropout(0.3), Dense(64, ReLU), Dense(10, softmax), 121,930 parameters, 6 epochs.
- **Training:** Adam optimizer, categorical cross-entropy, batch size 64.
- **Evaluation:** accuracy and loss on the untouched test set, training curves, confusion matrix and misclassified examples.

## Results

| Model | Parameters | Epochs | Test accuracy | Test loss |
|---|---|---|---|---|
| Dense network | 109,386 | 10 | 97.83% | 0.0838 |
| CNN | 121,930 | 6 | **99.05%** | 0.0309 |

- The CNN misclassified **95 of 10,000** test images, about 56% fewer errors than the dense network (about 217), with a similar number of parameters.
- The dense network shows mild overfitting (training accuracy 99.44% vs validation 98.12% in the last epoch). The CNN's training and validation accuracy are almost equal (99.07% and 99.02%).

## Conclusion
Convolutional layers exploit the spatial structure of images by detecting local patterns such as edges and curves, which gives higher accuracy than dense layers at a similar model size.

## Limitations
- MNIST is simple and clean, so results do not carry over directly to harder images.
- No hyperparameter tuning; each model was trained once.

## How to run
1. Open `MNIST_Digit_Recognition.ipynb` in [Google Colab](https://colab.research.google.com) (File, then Upload notebook).
2. Click **Runtime**, then **Run all**. Training takes about 5 minutes (a GPU is optional).

**Tools:** Python, TensorFlow/Keras, NumPy, Matplotlib, scikit-learn.

**Next step:** apply the same CNN approach to medical images (classification or segmentation), my main research interest.
