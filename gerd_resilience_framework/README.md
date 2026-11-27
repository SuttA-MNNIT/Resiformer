# Modular Cyber-Physical Anomaly Detection Framework

This package provides a modular, extensible training and prediction pipeline with a plugin-based `@register_model` registry for multivariate time-series anomaly detection.

## Key Features

- **Plug-and-Play Model Registry**: Add new anomaly detectors by creating a module in `src/models/` decorated with `@register_model(...)` inheriting from `src.models.base_model.BaseModel`.
- **Automated Model Evaluation**: Discovers, fits, and evaluates registered models inside the pipeline.
- **End-to-End Pipeline & API**: Includes data ingestion, preprocessing, model training, evaluation, and a Flask prediction app (`app.py`).
