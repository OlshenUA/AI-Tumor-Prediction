import os
from keras.src.legacy.preprocessing.image import ImageDataGenerator
from keras.src.models import Sequential
from keras import layers
from keras import optimizers
from keras.src.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from keras.src.utils import array_to_img
import warnings
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from keras.src.utils import array_to_img

warnings.filterwarnings("ignore", category=UserWarning)

# Root path to the data
rootPath = 'C:/Users/aleks/PycharmProjects/AI/finals'
train_path = 'C:/Users/aleks/PycharmProjects/AI/finals/Train'
test_path = 'C:/Users/aleks/PycharmProjects/AI/finals/Test'

# Image data generator with rescaling and augmentation
imageGenerator = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.5, 1.5],
    horizontal_flip=True,
    zoom_range=0.2,
    validation_split=0.2         # 20% of the data for validation
)

trainGen = imageGenerator.flow_from_directory(
    train_path,
    #target_size=(120, 120),
    batch_size=8,
    class_mode='binary',
    subset='training'
)

validationGen = imageGenerator.flow_from_directory(
    train_path,
    #target_size=(120, 120),
    batch_size=8,
    class_mode='binary',
    subset='validation'
)

testGenerator = ImageDataGenerator(rescale=1. / 255)

testGen = testGenerator.flow_from_directory(
    test_path,
    #target_size=(120, 120),
    batch_size=1,
    class_mode='binary',
    shuffle=True
)
# Define the model
model = Sequential([
    #layers.InputLayer(input_shape=(120, 120, 3)),
    layers.Conv2D(16, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.summary()

# Compile the model
opt = optimizers.Adam(learning_rate=0.0005)
model.compile(
    optimizer=opt,
    loss='binary_crossentropy',
    metrics=['acc']
)

# Train the model
history = model.fit(
    trainGen,
    epochs=111,
    steps_per_epoch=max(1, trainGen.samples // trainGen.batch_size),
    validation_data=validationGen,
    validation_steps = max(1, validationGen.samples // validationGen.batch_size),
)


# Plot the training history
def show_graph(history_dict):
    accuracy = history_dict['acc']
    val_accuracy = history_dict['val_acc']
    loss = history_dict['loss']
    val_loss = history_dict['val_loss']
    epochs_range = range(1, len(loss) + 1)

    plt.figure(figsize=(16, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, accuracy, label='Training Accuracy')
    plt.plot(epochs_range, val_accuracy, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()


# Display the graph
show_graph(history.history)

# Prediction example
cls_index = ['Healthy', 'Tumor']

# Function to display ROC curve
def plot_roc_curve(generator, model):
    y_true = generator.classes
    y_pred = model.predict(generator, verbose=1).ravel()

    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.show()

# Function to display confusion matrix
def plot_confusion_matrix(generator, model):
    y_true = []
    y_pred_classes = []

    # Iterate through all images in the test set
    for i in range(generator.samples // generator.batch_size):
        img, label = next(generator)

        # Make predictions
        prediction = model.predict(img, verbose=0)
        predicted_class = (prediction[0][0] > 0.5).astype(int)

        # Store the true labels and predicted labels
        y_true.append(label[0])  # Actual class
        y_pred_classes.append(predicted_class)  # Predicted class

    # Convert lists to numpy arrays
    y_true = np.array(y_true)
    y_pred_classes = np.array(y_pred_classes)

    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred_classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=generator.class_indices.keys())

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title('Confusion Matrix')
    plt.show()


def display_multiple_predictions(generator, model, num_sets=10):
    cls_index = ['Healthy', 'Tumor']

    for set_num in range(num_sets):
        plt.figure(figsize=(16, 16))
        for i in range(16):
            img, label = next(generator)  # Get next batch

            # Make a prediction
            prediction = model.predict(img, verbose=0)
            predicted_class = cls_index[int(prediction[0][0] > 0.5)]
            actual_class = cls_index[int(label[0])]

            # Display the image
            plt.subplot(4, 4, i + 1)
            plt.imshow(array_to_img(img[0]))
            plt.title(f"Pred: {predicted_class}\nActual: {actual_class}")
            plt.axis('off')

        plt.suptitle(f"Set {set_num + 1} of {num_sets}", fontsize=16)
        plt.tight_layout()
        plt.show()

plot_roc_curve(testGen, model)
plot_confusion_matrix(testGen, model)
display_multiple_predictions(testGen, model, 3)