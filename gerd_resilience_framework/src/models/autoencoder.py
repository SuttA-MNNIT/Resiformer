import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from .base_model import BaseModel
from . import register_model

# Note: Keras models cannot be pickled, so we handle them as a special case.
# For this example, we will focus on the training and prediction logic.
# A full implementation would require custom save/load logic in utils.py.

@register_model("Autoencoder")
class AutoencoderModel(BaseModel):
    def __init__(self):
        self.model = None
        self.threshold = 0.0

    def get_model(self):
        # Define the Autoencoder architecture
        input_dim = 10  # This should match the number of features
        encoding_dim = 5
        
        input_layer = Input(shape=(input_dim,))
        encoder = Dense(encoding_dim, activation="tanh")(input_layer)
        decoder = Dense(input_dim, activation="sigmoid")(encoder)
        autoencoder = Model(inputs=input_layer, outputs=decoder)
        autoencoder.compile(optimizer='adam', loss='mean_squared_error')
        return autoencoder

    def train(self, X_train, y_train=None):
        """Custom training method for the Keras Autoencoder."""
        self.model = self.get_model()
        self.model.fit(X_train, X_train, epochs=50, batch_size=32, shuffle=True, validation_split=0.1, verbose=0)
        
        # Calculate reconstruction error threshold on training data
        predictions = self.model.predict(X_train)
        mse = np.mean(np.power(X_train - predictions, 2), axis=1)
        self.threshold = np.quantile(mse, 0.95) # Anomalies are the top 5% of errors
        
        logging.info(f"Autoencoder training complete. Anomaly threshold set to: {self.threshold}")
        return self

    def predict(self, model_instance, X_test):
        """Custom prediction method for the Autoencoder."""
        # model_instance here is 'self' from the trained object
        predictions = model_instance.model.predict(X_test)
        mse = np.mean(np.power(X_test - predictions, 2), axis=1)
        
        # If reconstruction error is > threshold, it's an anomaly (-1)
        return np.where(mse > model_instance.threshold, -1, 1)