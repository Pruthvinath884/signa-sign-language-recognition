"""
Dual-Branch TensorFlow / Keras Architectures for Signa (Phases 4 & 5).

Cleanly separates:
  1. Dynamic Gesture Sequence Branch (`GRU` — for real temporal videos & webcam sequences)
  2. Static Sign Posture / Alphabet Branch (`MLP` — for single-frame static images & steady holds,
     never synthesizing fake 30-frame movement videos from static image collections).
"""

from typing import Tuple

import tensorflow as tf


def build_dynamic_gru_classifier(
    num_classes: int,
    sequence_length: int = 30,
    num_features: int = 136,
    gru_units_1: int = 128,
    gru_units_2: int = 64,
    dense_units: int = 64,
    dropout_rate: float = 0.25,
    learning_rate: float = 1e-3,
    bidirectional_first: bool = False,
) -> tf.keras.Model:
    """
    Build a scalable TensorFlow/Keras GRU sequence classifier supporting 1-hand (63),
    two-hand relational (136), or multimodal Hand+Pose (160/176) temporal sequences.
    """
    if num_classes < 2:
        raise ValueError("Dynamic GRU classifier requires >= 2 classes.")

    inputs = tf.keras.Input(shape=(sequence_length, num_features), name="dynamic_landmark_sequence")
    x = tf.keras.layers.LayerNormalization(name="seq_layer_norm")(inputs)
    if bidirectional_first:
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(
                gru_units_1 // 2,
                return_sequences=True,
                dropout=dropout_rate,
            ),
            name="gru_bi_1",
        )(x)
    else:
        x = tf.keras.layers.GRU(
            gru_units_1,
            return_sequences=True,
            dropout=dropout_rate,
            name="gru_1",
        )(x)
    x = tf.keras.layers.GRU(
        gru_units_2,
        return_sequences=False,
        dropout=dropout_rate,
        name="gru_2",
    )(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="gru_dense_proj")(x)
    x = tf.keras.layers.Dropout(min(0.45, dropout_rate + 0.05), name="gru_head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="dynamic_gesture_probs",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="signa_dynamic_gru_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_static_landmark_classifier(
    num_classes: int,
    num_features: int = 136,
    hidden_units: Tuple[int, int] = (192, 96),
    dropout_rate: float = 0.25,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build a dedicated single-frame static landmark classifier (`(batch, num_features)`)
    for static ISL alphabets, numerals, and stationary handshape datasets.
    """
    if num_classes < 2:
        raise ValueError("Static classifier requires >= 2 classes.")

    inputs = tf.keras.Input(shape=(num_features,), name="static_landmark_frame")
    x = tf.keras.layers.LayerNormalization(name="static_layer_norm")(inputs)
    x = tf.keras.layers.Dense(hidden_units[0], activation="relu", name="static_dense_1")(x)
    x = tf.keras.layers.BatchNormalization(name="static_bn_1")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="static_drop_1")(x)
    x = tf.keras.layers.Dense(hidden_units[1], activation="relu", name="static_dense_2")(x)
    x = tf.keras.layers.BatchNormalization(name="static_bn_2")(x)
    x = tf.keras.layers.Dropout(min(0.45, dropout_rate + 0.05), name="static_drop_2")(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="static_sign_probs",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="signa_static_landmark_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
