import tensorflow as tf
import numpy as np
import cv2


def generate_gradcam(
    img_array,
    model,
    pred_index=None
):
    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    feature_extractor = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=base_model.get_layer("out_relu").output
    )

    rescaled_image = model.get_layer("rescaling_1")(
        img_array
    )

    feature_maps = feature_extractor(
        rescaled_image,
        training=False
    )

    with tf.GradientTape() as tape:
        tape.watch(feature_maps)

        pooled = model.get_layer(
            "global_average_pooling2d"
        )(feature_maps)

        dropped = model.get_layer(
            "dropout_1"
        )(pooled, training=False)

        predictions = model.get_layer("dense_2")(dropped)

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])

        class_score = predictions[:, pred_index]

    grads = tape.gradient(class_score, feature_maps)

    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    heatmap = feature_maps[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
    )

    return heatmap.numpy(), predictions.numpy()