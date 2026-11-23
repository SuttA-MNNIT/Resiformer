# AI-Centric Framework for GERD’s Cyber–Physical Resilience

This project provides a highly modular and extensible framework for the research paper: "Data Integrity, Detection Latency, and Recovery: An AI-Centric Framework for GERD’s Cyber–Physical Resilience".

## Key Features

- **Plug-and-Play Model Architecture**: Add new anomaly detection algorithms by simply creating a new file in `src/models/`. No changes to the core training pipeline are needed.
- **Automated Model Evaluation**: The framework automatically discovers, trains, and evaluates all available models, selecting the best one based on F1-score.
- **End-to-End Pipeline**: Includes modules for data ingestion, preprocessing, model training, and a basic Flask web application for prediction.

## How to Add a New Model

1.  Create a new Python file in `src/models/` (e.g., `my_new_model.py`).
2.  Inside the file, create a class that inherits from `src.models.base_model.BaseModel`.
3.  Implement the `get_model()` method to return your model instance.
4.  Add the `@register_model("Your Model Name")` decorator to your class.

The training pipeline will automatically pick it up. See the "How to Integrate State-of-the-Art Models" section for advanced examples.