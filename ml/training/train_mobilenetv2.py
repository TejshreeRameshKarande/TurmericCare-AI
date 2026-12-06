
import tensorflow as tf
from tensorflow.keras import layers, models


def build_mobilenetv2_model(
    input_shape=(224, 224, 3),
    num_classes=5
):
    # Load pretrained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)

    # Dataset pixels are already normalized to [0, 1].
    # MobileNetV2 expects values in [-1, 1].
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    mobilenet_model = build_mobilenetv2_model()
    mobilenet_model.summary()
