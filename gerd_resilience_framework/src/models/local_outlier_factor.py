from sklearn.neighbors import LocalOutlierFactor
from src.models.base_model import BaseModel
from src.models import register_model

@register_model("Local Outlier Factor")
class LOFModel(BaseModel):
    def get_model(self):
        # Reduced n_neighbors to a more sensible default
        return LocalOutlierFactor(n_neighbors=20, contamination='auto', novelty=True)