"""
Multi-architecture TensorFlow / Keras sequence and static gesture classifiers for Signa.

Architectures evaluated cleanly for laptop CPU efficiency and ISL sequence modeling:
  - gru:        Regularized stacked GRU (default baseline & fast temporal learner)
  - lstm:       Regularized stacked LSTM (alternative gated recurrent sequence model)
  - tcn:        Lightweight dilated 1D Temporal Convolutional Network (lowest CPU latency)
  - bigru:      Bidirectional GRU with temporal avg+max pooling (for complex 2-hand/multimodal signs)
  - static_mlp: Lightweight static posture head combining pooled average & max joint features
"""

from typing import Dict, List

import tensorflow as tf

from backend.config import NUM_FEATURES, SEQUENCE_LENGTH

MODEL_ARCHITECTURES: Dict[str, str] = {
    "gru": "Stacked GRU (Temporal Sequence)",
    "tcn": "Temporal 1D-CNN (Fast CPU)",
    "lstm": "Stacked LSTM (Long-Range Recurrent)",
    "bigru": "Bidirectional GRU + Dual Pooling",
    "static_mlp": "Static Posture Classifier (Pooled Pose)",
}


def list_supported_architectures() -> List[str]:
    """Return ordered list of supported Keras classifier architecture keys."""
    return list(MODEL_ARCHITECTURES.keys())


def build_model(
    architecture: str = "gru",
    num_classes: int = 4,
    sequence_length: int = SEQUENCE_LENGTH,
    num_features: int = NUM_FEATURES,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.25,
) -> tf.keras.Model:
    """
    Build and compile the requested TensorFlow/Keras classifier with a uniform
    (sequence_length, num_features) input contract for full pipeline parity.
    """
    arch = str(architecture or "gru").strip().lower()
    if arch not in MODEL_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. Choose from {list_supported_architectures()}."
        )
    if num_classes < 2:
        raise ValueError("At least 2 gesture classes are required to build a classifier.")

    inputs = tf.keras.Input(shape=(sequence_length, num_features), name="landmark_sequence")
    x = tf.keras.layers.LayerNormalization(name="feature_norm")(inputs)

    if arch == "gru":
        x = tf.keras.layers.GRU(96, return_sequences=True, dropout=dropout_rate, name="gru_layer_1")(x)
        x = tf.keras.layers.GRU(48, return_sequences=False, dropout=dropout_rate, name="gru_layer_2")(x)
        x = tf.keras.layers.Dense(48, activation="relu", name="dense_features")(x)
    elif arch == "lstm":
        x = tf.keras.layers.LSTM(96, return_sequences=True, dropout=dropout_rate, name="lstm_layer_1")(x)
        x = tf.keras.layers.LSTM(48, return_sequences=False, dropout=dropout_rate, name="lstm_layer_2")(x)
        x = tf.keras.layers.Dense(48, activation="relu", name="dense_features")(x)
    elif arch == "tcn":
        x = tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu", name="tcn_conv_1")(x)
        x = tf.keras.layers.BatchNormalization(name="tcn_bn_1")(x)
        x = tf.keras.layers.Dropout(min(0.4, dropout_rate), name="tcn_drop_1")(x)
        x = tf.keras.layers.Conv1D(
            64, kernel_size=3, dilation_rate=2, padding="same", activation="relu", name="tcn_conv_2"
        )(x)
        avg_p = tf.keras.layers.GlobalAveragePooling1D(name="tcn_gap")(x)
        max_p = tf.keras.layers.GlobalMaxPooling1D(name="tcn_gmp")(x)
        x = tf.keras.layers.Concatenate(name="tcn_pool_concat")([avg_p, max_p])
        x = tf.keras.layers.Dense(48, activation="relu", name="dense_features")(x)
    elif arch == "bigru":
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(56, return_sequences=True, dropout=dropout_rate),
            name="bigru_layer_1",
        )(x)
        avg_p = tf.keras.layers.GlobalAveragePooling1D(name="bigru_gap")(x)
        max_p = tf.keras.layers.GlobalMaxPooling1D(name="bigru_gmp")(x)
        x = tf.keras.layers.Concatenate(name="bigru_pool_concat")([avg_p, max_p])
        x = tf.keras.layers.Dense(64, activation="relu", name="dense_features")(x)
    else:  # static_mlp
        avg_p = tf.keras.layers.GlobalAveragePooling1D(name="static_mean_pose")(x)
        max_p = tf.keras.layers.GlobalMaxPooling1D(name="static_peak_pose")(x)
        x = tf.keras.layers.Concatenate(name="static_pose_concat")([avg_p, max_p])
        x = tf.keras.layers.Dense(96, activation="relu", name="static_hidden_1")(x)
        x = tf.keras.layers.Dropout(min(0.4, dropout_rate + 0.05), name="static_drop_1")(x)
        x = tf.keras.layers.Dense(48, activation="relu", name="dense_features")(x)

    x = tf.keras.layers.Dropout(min(0.45, dropout_rate + 0.05), name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="gesture_probabilities",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"signa_isl_{arch}_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
