"""Pydantic request/response models (validated inputs, documented outputs)."""
from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field

# A malignant tumour from the dataset (row 0), shown pre-filled in /docs
EXAMPLE_MALIGNANT = {
    "mean_radius": 17.99, "mean_texture": 10.38, "mean_perimeter": 122.8, "mean_area": 1001.0,
    "mean_smoothness": 0.1184, "mean_compactness": 0.2776, "mean_concavity": 0.3001,
    "mean_concave_points": 0.1471, "mean_symmetry": 0.2419, "mean_fractal_dimension": 0.07871,
}
# A benign tumour from the dataset (row 19)
EXAMPLE_BENIGN = {
    "mean_radius": 13.54, "mean_texture": 14.36, "mean_perimeter": 87.46, "mean_area": 566.3,
    "mean_smoothness": 0.09779, "mean_compactness": 0.08129, "mean_concavity": 0.06664,
    "mean_concave_points": 0.04781, "mean_symmetry": 0.1885, "mean_fractal_dimension": 0.05766,
}


class TumorFeatures(BaseModel):
    """The 10 'mean' cell-nucleus measurements of one tumour sample.
    Limits are generous physical bounds around the dataset's observed ranges."""
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE_MALIGNANT]})

    mean_radius: float = Field(..., gt=0, le=50, description="Mean radius (dataset range 6.98–28.11)")
    mean_texture: float = Field(..., gt=0, le=60, description="Mean texture (9.71–39.28)")
    mean_perimeter: float = Field(..., gt=0, le=300, description="Mean perimeter (43.79–188.5)")
    mean_area: float = Field(..., gt=0, le=4000, description="Mean area (143.5–2501)")
    mean_smoothness: float = Field(..., gt=0, le=1, description="Mean smoothness (0.053–0.163)")
    mean_compactness: float = Field(..., ge=0, le=1, description="Mean compactness (0.019–0.345)")
    mean_concavity: float = Field(..., ge=0, le=1, description="Mean concavity (0–0.427)")
    mean_concave_points: float = Field(..., ge=0, le=1, description="Mean concave points (0–0.201)")
    mean_symmetry: float = Field(..., gt=0, le=1, description="Mean symmetry (0.106–0.304)")
    mean_fractal_dimension: float = Field(..., gt=0, le=1, description="Mean fractal dimension (0.050–0.097)")

    def as_row(self):
        return [
            self.mean_radius, self.mean_texture, self.mean_perimeter, self.mean_area,
            self.mean_smoothness, self.mean_compactness, self.mean_concavity,
            self.mean_concave_points, self.mean_symmetry, self.mean_fractal_dimension,
        ]


class LegacyResponse(BaseModel):
    """Same shape as the original lab's IrisResponse, for the deprecated /predict endpoint."""
    response: int


class Prediction(BaseModel):
    class_id: int
    diagnosis: str
    malignant_probability: float
    confidence: float
    probabilities: Dict[str, float]


class PredictResponse(BaseModel):
    prediction: Prediction
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"instances": [EXAMPLE_MALIGNANT, EXAMPLE_BENIGN]}]})

    instances: List[TumorFeatures] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    malignant_count: int
    threshold: float
    predictions: List[Prediction]
    model_version: str


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow field names starting with "model_"

    model_type: str
    dataset: str
    version: str
    trained_at: str
    max_depth: int
    test_accuracy: float
    features: List[str]
    classes: List[str]
    sklearn_version: str
