import os

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# Dataset directories
train_dir = "dataset/train"
val_dir = "dataset/val"

# Image preprocessing
datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode="binary"
)

val_data = datagen.flow_from_directory(
    val_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode="binary"
)

# Model (Transfer Learning with ResNet50)
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))

model = Sequential([
    base_model,
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer=Adam(learning_rate=0.0001), loss="binary_crossentropy", metrics=["accuracy"])

# Save best model during training
checkpoint = ModelCheckpoint("imagedetection_model.h5", monitor="val_accuracy", save_best_only=True)

# Train model
model.fit(train_data, validation_data=val_data, epochs=5, callbacks=[checkpoint])

print("✅ Training complete. Model saved as imagedetection_model.h5")
