from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def build_model(input_dim: int) -> Sequential:
    """Builds and returns the Keras Sequential ANN model architecture."""
    model = Sequential([
        Dense(64, activation="relu", input_shape=(input_dim,)),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    return model
