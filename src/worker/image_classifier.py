
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image
from transformers import pipeline


class GrievanceImageClassifier:
    def __init__(self):
        self.model = pipeline(
            "image-classification",
            model="google/vit-base-patch16-224"
        )

    def classify(self, image_url: str = None, image_path: str = None) -> dict:
        if image_path:
            image = Image.open(image_path).convert("RGB")
        elif image_url:
            response = requests.get(
                image_url,
                headers={
                    "User-Agent": "Mozilla/5.0"
                },
                timeout=30
            )
            response.raise_for_status()
            image = Image.open(
                BytesIO(response.content)
            ).convert("RGB")
        else:
            raise ValueError("Provide image_url or image_path")

        predictions = self.model(image, top_k=3)

        return {
            "predictions": [
                {
                    "label": item["label"],
                    "confidence": round(float(item["score"]), 4)
                }
                for item in predictions
            ]
        }