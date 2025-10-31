import random
import numpy as np
import tensorflow as tf
import os
import shutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Lambda, Dense, Flatten, BatchNormalization, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set random seeds for reproducibility
random.seed(0)
np.random.seed(0)
tf.random.set_seed(0)

def prepare_data(base_dir, train_dir, test_dir, test_size=0.2):
    for disease_class in os.listdir(base_dir):
        class_path = os.path.join(base_dir, disease_class)
        if os.path.isdir(class_path):
            images = os.listdir(class_path)
            train_images, test_images = train_test_split(images, test_size=test_size, random_state=0)

            train_class_dir = os.path.join(train_dir, disease_class)
            test_class_dir = os.path.join(test_dir, disease_class)
            os.makedirs(train_class_dir, exist_ok=True)
            os.makedirs(test_class_dir, exist_ok=True)

            for img in train_images:
                shutil.copy(os.path.join(class_path, img), os.path.join(train_class_dir, img))
            for img in test_images:
                shutil.copy(os.path.join(class_path, img), os.path.join(test_class_dir, img))

def build_model(image_size, num_classes):
    inception = InceptionV3(input_shape=image_size + [3], weights='imagenet', include_top=False)
    for layer in inception.layers:
        layer.trainable = False

    x = Flatten()(inception.output)
    x = BatchNormalization()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    prediction = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inception.input, outputs=prediction)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    return model

def augment_and_repeat(generator, folders):
    def generator_func():
        for batch in generator:
            if batch[0].shape[0] == 0:  # Skip empty batches
                continue
            yield batch[0], batch[1]  # Yield images and labels

    dataset = tf.data.Dataset.from_generator(
        generator_func,
        output_signature=(
            tf.TensorSpec(shape=(None, 224, 224, 3), dtype=tf.float32),  # Image batch
            tf.TensorSpec(shape=(None, len(folders)), dtype=tf.float32),  # Labels batch
        )
    )
    dataset = dataset.repeat()  # Repeat dataset infinitely
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)  # Optimize pipeline
    return dataset

def plot_metrics_and_confusion_matrix(history, test_set, model, folders):
    # Plot Training and Testing Accuracy and Loss
    train_loss = history.history['loss']
    train_accuracy = history.history['accuracy']
    val_loss = history.history['val_loss']
    val_accuracy = history.history['val_accuracy']

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(train_accuracy, label='Train Accuracy', color='blue', marker='o')
    ax1.plot(val_accuracy, label='Test Accuracy', color='green', marker='o')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    ax2.plot(train_loss, label='Train Loss', color='red', marker='o')
    ax2.plot(val_loss, label='Test Loss', color='orange', marker='o')
    ax2.set_ylabel('Loss', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.legend(loc='upper right')

    plt.title('Training and Testing Metrics')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Generate Confusion Matrix
    y_true = []
    y_pred = []

    for images, labels in test_set:
        predictions = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels, axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=folders)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
    plt.title('Confusion Matrix')
    plt.show()

def train_model_with_tf_dataset(model, train_dir, test_dir, image_size, batch_size, epochs, results_file):
    train_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Prepare generators
    original_training_set = train_datagen.flow_from_directory(train_dir,
                                                              target_size=image_size,
                                                              batch_size=batch_size,
                                                              class_mode='categorical')

    original_test_set = test_datagen.flow_from_directory(test_dir,
                                                         target_size=image_size,
                                                         batch_size=batch_size,
                                                         class_mode='categorical',
                                                         shuffle=False)

    folders = list(original_training_set.class_indices.keys())
    training_set = augment_and_repeat(original_training_set, folders)
    test_set = augment_and_repeat(original_test_set, folders)

    # Train the model
    history = model.fit(
        training_set,
        validation_data=test_set,
        epochs=epochs,
        steps_per_epoch=original_training_set.samples // batch_size,
        validation_steps=original_test_set.samples // batch_size
    )

    # Save results to file
    with open(results_file, "w") as f:
        f.write("Training Results:\n")
        f.write(f"Loss: {history.history['loss'][-1]}\n")
        f.write(f"Accuracy: {history.history['accuracy'][-1]}\n")
        f.write(f"Validation Loss: {history.history['val_loss'][-1]}\n")
        f.write(f"Validation Accuracy: {history.history['val_accuracy'][-1]}\n")

    # Plot metrics and confusion matrix
    plot_metrics_and_confusion_matrix(history, original_test_set, model, folders)

if __name__ == "__main__":
    # Paths and configurations
    BASE_DIR = r'C:/Users/ajith/Desktop/FYP/Datasets/Crop Diseases'
    OUTPUT_DIR = 'Split_Dataset'
    TRAIN_DIR = os.path.join(OUTPUT_DIR, 'train')
    TEST_DIR = os.path.join(OUTPUT_DIR, 'test')
    IMAGE_SIZE = [224, 224]
    BATCH_SIZE = 32
    EPOCHS = 10
    RESULTS_FILE = "training_results.txt"

    # Prepare dataset
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)
    prepare_data(BASE_DIR, TRAIN_DIR, TEST_DIR)

    # Build and train model
    folders = os.listdir(TRAIN_DIR)
    model = build_model(IMAGE_SIZE, len(folders))
    model.summary()
    train_model_with_tf_dataset(model, TRAIN_DIR, TEST_DIR, IMAGE_SIZE, BATCH_SIZE, EPOCHS, RESULTS_FILE)

    print(f"Training results saved to {RESULTS_FILE}")
