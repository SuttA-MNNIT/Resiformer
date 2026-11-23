from sklearn.svm import OneClassSVM
from .base_model import BaseModel
from . import register_model

@register_model("One-Class SVM")
class OneClassSVMModel(BaseModel):
    def get_model(self):
        return OneClassSVM(nu=0.1, kernel="rbf", gamma=0.1)