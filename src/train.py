
import tensorflow as tf
import tensorflow_datasets as tfds

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 3

def prepare_image(image, label):
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def build_model():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1)
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(160, 160, 3)),
        augmentation,
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    (train_data, validation_data), info = tfds.load(
        "cats_vs_dogs",
        split=["train[:80%]", "train[80%:]"],
        as_supervised=True,
        with_info=True
    )

    train_ds = (
        train_data.map(prepare_image, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(1000)
        .take(4000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    validation_ds = (
        validation_data.map(prepare_image, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(1000, seed=42, reshuffle_each_iteration=False)
        .take(1000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model()
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=EPOCHS
    )

    model.save("cat_dog_cnn_model.keras")
    print("Training completed and model saved.")

if __name__ == "__main__":
    main()
