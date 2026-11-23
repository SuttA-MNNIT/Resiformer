import os
import sys
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models
from src.models import MODELS_REGISTRY

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1], train_array[:, -1],
                test_array[:, :-1], test_array[:, -1]
            )

            models = MODELS_REGISTRY
            if not models:
                raise CustomException("No models found in registry.", sys)
            
            logging.info(f"Evaluating {len(models)} models: {list(models.keys())}")
            model_report = evaluate_models(X_train, y_train, X_test, y_test, models)
            
            logging.info(f"Model Evaluation Report:\n{model_report}")
            
            best_model_name = max(model_report, key=lambda name: model_report[name]['f1_score'])
            best_model_score = model_report[best_model_name]['f1_score']
            
            if best_model_score < 0.6:
                raise CustomException(f"Best model F1-score ({best_model_score}) is below threshold 0.6", sys)

            best_model_wrapper = models[best_model_name]
            final_model = best_model_wrapper.train(X_train[y_train == 0])

            logging.info(f"Best model is '{best_model_name}' with F1-score: {best_model_score}")
            save_object(self.model_trainer_config.trained_model_file_path, final_model)

            return best_model_score

        except Exception as e:
            raise CustomException(e, sys)
