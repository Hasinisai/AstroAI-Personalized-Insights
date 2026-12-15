"""
Neural Network Module
=====================
Builds, trains, and loads a TensorFlow / Keras feedforward neural network
for multi-class astrology interpretation classification.

Architecture:
  Input → Dense(128, ReLU) → Dropout → Dense(64, ReLU) → Dropout →
  Dense(32, ReLU) → Dropout → Dense(num_classes, Softmax)

Loss     : Sparse Categorical Cross-Entropy
Optimizer: Adam
Callbacks: EarlyStopping on val_loss
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import NEURAL_NETWORK_PARAMS, MODEL_FILES


def _check_tensorflow():
    """Return True if TensorFlow is importable and compatible with NumPy, False otherwise."""
    try:
        import numpy as np
        # TensorFlow 2.x compiled binaries for Python 3.12 require NumPy 1.x
        if int(np.__version__.split(".")[0]) >= 2:
            return False
        import tensorflow as tf  # noqa: F401
        return True
    except (ImportError, SystemError, Exception):
        return False


TENSORFLOW_AVAILABLE = _check_tensorflow()


def build_model(input_dim: int, num_classes: int):
    """
    Build and compile the Keras feedforward neural network.

    Parameters
    ----------
    input_dim   : number of input features
    num_classes : number of output classes

    Returns
    -------
    keras.Model
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    params = NEURAL_NETWORK_PARAMS

    model = keras.Sequential(name="AstroAI_NN")
    model.add(layers.Input(shape=(input_dim,)))

    for units in params["hidden_layers"]:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(params["dropout_rate"]))

    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_neural_network(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    save_path: str = None,
):
    """
    Train the neural network with early stopping.

    Returns
    -------
    model   : trained Keras model
    history : training history dict
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    params = NEURAL_NETWORK_PARAMS

    model = build_model(X_train.shape[1], num_classes)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=params["patience"],
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        callbacks=[early_stop],
        verbose=1,
    )

    if save_path is None:
        save_path = MODEL_FILES["neural_network"]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"  Neural network saved → {save_path}")

    return model, history.history


def load_neural_network(path: str = None):
    """Load a saved Keras model."""
    import tensorflow as tf
    if path is None:
        path = MODEL_FILES["neural_network"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Neural network model not found at {path}")
    return tf.keras.models.load_model(path)
