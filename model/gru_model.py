"""
GRU (Gated Recurrent Unit) sequence classification architecture in TensorFlow / Keras.

Supports configurable sequence lengths, single-hand (63), two-hand (126), and
future multimodal feature schemas (hand + pose + face) across scalable ISL vocabularies.
"""

from typing import Tuple

import tensorflow as tf

from backend.config import NUM_FEATURES, SEQUENCE_LENGTH


def build_gru_model(
    num_classes: int,
    sequence_length: int = SEQUENCE_LENGTH,
    num_features: int = NUM_FEATURES,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build and compile a regularized stacked GRU classifier for ISL gesture sequences.

    Architecture:
      Input (sequence_length, num_features)
      -> LayerNormalization
      -> GRU(96, return_sequences=True, dropout=0.25)
      -> GRU(48, return_sequences=False, dropout=0.25)
      -> Dense(48, activation='relu')
      -> Dropout(0.30)
      -> Dense(num_classes, activation='softmax')
    """
    if num_classes < 2:
        raise ValueError("At least 2 gesture classes are required to build the GRU classifier.")

    inputs = tf.keras.Input(shape=(sequence_length, num_features), name="landmark_sequence")
    x = tf.keras.layers.LayerNormalization(name="feature_norm")(inputs)
    x = tf.keras.layers.GRU(
        96,
        return_sequences=True,
        dropout=0.25,
        name="gru_layer_1",
    )(x)
    x = tf.keras.layers.GRU(
        48,
        return_sequences=False,
        dropout=0.25,
        name="gru_layer_2",
    )(x)
    x = tf.keras.layers.Dense(48, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(0.30, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="gesture_probabilities",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="signa_isl_gru_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_input_shape() -> Tuple[int, int]:
    """Return default (sequence_length, num_features) per sequence."""
    return (SEQUENCE_LENGTH, NUM_FEATURES)
