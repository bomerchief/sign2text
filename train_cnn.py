import tensorflow as tf
from tensorflow.keras.mixed_precision import set_global_policy
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
import json

# -----------------------
# GPU SETUP
# -----------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    set_global_policy('mixed_float16')  # ~2x speedup on modern GPUs
    print(f"✅ Using GPU: {[g.name for g in gpus]}")
else:
    print("⚠️  No GPU found, using CPU")

# -----------------------
# SETTINGS
# -----------------------
IMG_SIZE   = 96
BATCH_SIZE = 32
EPOCHS     = 50
TRAIN_DIR  = "data/train"

# -----------------------
# DATA GENERATOR (WITH SPLIT)
# -----------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2   # 🔥 KEY FIX
)

# -----------------------
# TRAIN GENERATOR
# -----------------------
train_generator = datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

# -----------------------
# VALIDATION GENERATOR
# -----------------------
val_generator = datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# -----------------------
# CLASS INFO
# -----------------------
num_classes = train_generator.num_classes
print("Classes:", num_classes)

# Save class indices
with open("class_indices.json", "w") as f:
    json.dump(train_generator.class_indices, f)

# -----------------------
# MODEL
# -----------------------
model = Sequential([

    # Block 1
    Conv2D(32, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4), input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    # Block 2
    Conv2D(64, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    # Block 3
    Conv2D(128, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Conv2D(128, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),

    # Block 4
    Conv2D(256, (3,3), activation='relu', padding='same',
           kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    GlobalAveragePooling2D(),

    Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    Dropout(0.5),
    Dense(128, activation='relu', kernel_regularizer=l2(1e-4)),
    Dropout(0.3),

    Dense(num_classes, activation='softmax', dtype='float32')  # keep float32 for stability with mixed precision
])

# -----------------------
# COMPILE
# -----------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),  # 🔥 slightly better LR
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------
# CALLBACKS
# -----------------------
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "asl_skeleton_model_best.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# -----------------------
# TRAIN
# -----------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop, reduce_lr, checkpoint]
)

# -----------------------
# SAVE MODEL
# -----------------------
model.save("asl_skeleton_model.keras")
print("✅ Model saved!")

# -----------------------
# EVALUATE
# -----------------------
loss, acc = model.evaluate(val_generator)
print(f"✅ Validation Accuracy: {acc*100:.2f}%")

# -----------------------
# PLOT
# -----------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title("Loss")
plt.xlabel("Epoch")
plt.legend()

plt.tight_layout()
plt.savefig("training_plot.png")
plt.show()