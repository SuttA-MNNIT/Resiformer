import sys
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation
from src.exception import CustomException
from src.logger import logging

class TrainingPipeline:
    def run(self):
        try:
            logging.info("--- Starting Training Pipeline ---")
            
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

            data_transformation = DataTransformation()
            train_arr, test_arr, _ = data_transformation.initiate_data_transformation(
                train_data_path, test_data_path
            )

            model_trainer = ModelTrainer()
            best_f1_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
            logging.info(f"Training completed. Best model F1 score: {best_f1_score}")

            model_eval = ModelEvaluation()
            model_eval.initiate_model_evaluation(test_arr)

            logging.info("--- Training Pipeline Completed Successfully ---")

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run()
