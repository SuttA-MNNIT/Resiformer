from sklearn.ensemble import IsolationForest
from .base_model import BaseModel
from . import register_model

@register_model("Isolation Forest")
class IsolationForestModel(BaseModel):
    def get_model(self):
        return IsolationForest(contamination='auto', random_state=42)
