from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator

class BaseModel(ABC):
    """Abstract Base Class for all anomaly detection models."""
    
    @abstractmethod
    def get_model(self) -> BaseEstimator:
        """Returns the underlying model instance."""
        pass

    def train(self, X_train, y_train=None):
        """Default training method for scikit-learn models."""
        model = self.get_model()
        model.fit(X_train)
        return model

    def predict(self, model, X_test):
        """Default prediction method for scikit-learn models."""
        return model.predict(X_test)