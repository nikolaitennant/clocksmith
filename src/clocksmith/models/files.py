"""Names of the files a saved model is made of.

Kept apart from the model classes so that code which only needs the names,
such as packing a run into an archive, does not import PyTorch or
scikit-learn.
"""

WEIGHTS_FILE = "model.pt"
SHAPE_FILE = "model_shape.json"
SKLEARN_FILE = "model.joblib"
XGBOOST_FILE = "model.ubj"
