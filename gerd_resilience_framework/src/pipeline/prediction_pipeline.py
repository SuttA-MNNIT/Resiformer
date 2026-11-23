import sys
import os
import pandas as pd
from src.exception import CustomException
from src.logger import logging
from src.utils import load_object

class PredictPipeline:
    """
    This class is responsible for loading the trained artifacts and making predictions.
    """
    def __init__(self):
        pass

    def predict(self, features):
        """
        Takes a DataFrame of features, transforms it using the saved preprocessor,
        and returns a prediction from the saved model.
        """
        try:
            # Define paths to the saved model and preprocessor
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

            logging.info("Loading model and preprocessor from artifacts.")
            # Load the objects
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)

            logging.info("Applying preprocessor to input features.")
            # Transform the input features
            data_scaled = preprocessor.transform(features)

            logging.info("Making prediction.")
            # Get predictions from the model
            preds = model.predict(data_scaled)

            return preds

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    """
    This class is responsible for mapping input data (e.g., from a web form)
    into a pandas DataFrame with the correct column names and structure.
    """
    def __init__(self,
                 sensor1: float,
                 sensor2: float,
                 sensor3: float,
                 sensor4: float,
                 sensor5: float,
                 sensor6: float,
                 sensor7: float,
                 sensor8: float,
                 sensor9: float,
                 sensor10: float):
        
        # Assign all sensor readings to instance attributes
        self.sensor1 = sensor1
        self.sensor2 = sensor2
        self.sensor3 = sensor3
        self.sensor4 = sensor4
        self.sensor5 = sensor5
        self.sensor6 = sensor6
        self.sensor7 = sensor7
        self.sensor8 = sensor8
        self.sensor9 = sensor9
        self.sensor10 = sensor10

    def get_data_as_data_frame(self):
        """
        Returns the collected sensor data as a pandas DataFrame.
        This is the format required by the prediction pipeline.
        """
        try:
            custom_data_input_dict = {
                "sensor1": [self.sensor1],
                "sensor2": [self.sensor2],
                "sensor3": [self.sensor3],
                "sensor4": [self.sensor4],
                "sensor5": [self.sensor5],
                "sensor6": [self.sensor6],
                "sensor7": [self.sensor7],
                "sensor8": [self.sensor8],
                "sensor9": [self.sensor9],
                "sensor10": [self.sensor10],
            }

            df = pd.DataFrame(custom_data_input_dict)
            logging.info("Custom input data converted to DataFrame.")
            return df

        except Exception as e:
            raise CustomException(e, sys)