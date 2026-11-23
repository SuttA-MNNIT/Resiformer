import os
import sys
import pickle
from sklearn.metrics import f1_score, precision_score, recall_score
from src.exception import CustomException
from src.logger import logging

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, models):
    report = {}
    for model_name, model_wrapper in models.items():
        try:
            logging.info(f"--- Evaluating model: {model_name} ---")
            
            # Train on normal data only (label 0)
            X_train_normal = X_train[y_train == 0]
            model_instance = model_wrapper.train(X_train_normal)

            y_test_pred = model_wrapper.predict(model_instance, X_test)
            
            # Map model output (-1 anomaly, 1 normal) to ground truth (1 anomaly, 0 normal)
            y_test_pred_mapped = [1 if pred == -1 else 0 for pred in y_test_pred]

            report[model_name] = {
                'f1_score': f1_score(y_test, y_test_pred_mapped),
                'precision': precision_score(y_test, y_test_pred_mapped),
                'recall': recall_score(y_test, y_test_pred_mapped)
            }
            logging.info(f"Evaluation for {model_name}: {report[model_name]}")

        except Exception as e:
            logging.error(f"Failed to evaluate model {model_name}: {e}")
            continue
            
    return report

def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)
