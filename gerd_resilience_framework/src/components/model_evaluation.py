import os
import sys
from sklearn.metrics import f1_score
from src.exception import CustomException
from src.logger import logging
from src.utils import load_object

class ModelEvaluation:
    def __init__(self):
        pass

    def initiate_model_evaluation(self, test_array):
        try:
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            # Load the pre-trained model (the best one saved by model_trainer)
            model_path = os.path.join("artifacts", "model.pkl")
            model = load_object(file_path=model_path)

            logging.info("Model loaded for final evaluation.")
            
            predictions = model.predict(X_test)

            # Map model output (-1 anomaly, 1 normal) to ground truth (1 anomaly, 0 normal)
            predictions_mapped = [1 if pred == -1 else 0 for pred in predictions]

            f1 = f1_score(y_test, predictions_mapped)
            
            logging.info(f"Final model evaluation on test set - F1 Score: {f1}")
            return f1

        except Exception as e:
            raise CustomException(e, sys)
