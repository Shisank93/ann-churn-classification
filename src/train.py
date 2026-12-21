import os
import datetime
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard
from src.config_manager import ConfigManager
from src.model import build_model

def train_model(X_train, y_train, X_test, y_test, config_manager: ConfigManager) -> tuple:
    """Compiles and trains the Keras ANN model with callbacks and config parameters."""
    training_config = config_manager.get_training_config()
    artifacts_config = config_manager.get_artifacts_config()
    
    epochs = training_config.get("epochs", 100)
    batch_size = training_config.get("batch_size", 32)
    learning_rate = training_config.get("learning_rate", 0.01)
    patience = training_config.get("early_stopping_patience", 10)
    
    # Resolve model output path
    model_path = config_manager.get_absolute_path(artifacts_config["model_path"])
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    # Reserve validation data from training only; keep test data untouched.
    seed = config_manager.get_data_config().get("random_state", 42)
    tf.keras.utils.set_random_seed(seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=seed, stratify=y_train
    )

    # Build model
    input_dim = X_train.shape[1]
    model = build_model(input_dim)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    # Setup callbacks
    log_dir = os.path.join(
        config_manager.get_absolute_path("logs"),
        "fit_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
    
    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True
    )
    
    # Train the model
    print(f"Training ANN model for up to {epochs} epochs with batch size {batch_size}...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[tensorboard_callback, early_stopping_callback],
        verbose=1
    )
    
    # Save the model
    model.save(model_path)
    print(f"Model saved successfully to: {model_path}")
    
    return model, history
