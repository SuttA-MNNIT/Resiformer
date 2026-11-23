from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from src.pipeline.prediction_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        # Create a CustomData object by reading the correct 'sensor' names from the form
        data = CustomData(
            sensor1=float(request.form.get('sensor1')),
            sensor2=float(request.form.get('sensor2')),
            sensor3=float(request.form.get('sensor3')),
            sensor4=float(request.form.get('sensor4')),
            sensor5=float(request.form.get('sensor5')),
            sensor6=float(request.form.get('sensor6')),
            sensor7=float(request.form.get('sensor7')),
            sensor8=float(request.form.get('sensor8')),
            sensor9=float(request.form.get('sensor9')),
            sensor10=float(request.form.get('sensor10'))
        )
        
        pred_df = data.get_data_as_data_frame()
        
        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)
        
        # -1 indicates an anomaly, 1 indicates normal
        if results[0] == -1:
            prediction_text = "Anomaly Detected: Potential Threat"
        else:
            prediction_text = "Normal Operation"
            
        # Pass the prediction result back to the template
        return render_template('home.html', results=prediction_text)

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)