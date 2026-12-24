from pathlib import Path
from src.worker.image_classifier import GrievanceImageClassifier

classifier = GrievanceImageClassifier()

images = {
    "Road damage": "data/grievance_images/road_damage/road.png",
    "Water problem": "data/grievance_images/road_damage/electricity/water.png",
    "Electricity problem": "data/grievance_images/road_damage/electricity/electricity.png",
}

for category, image_path in images.items():
    print(f"\n--- {category} ---")

    if not Path(image_path).is_file():
        print(f"Image not found: {image_path}")
        continue

    try:
        result = classifier.classify(image_path=image_path)
        for prediction in result["predictions"]:
            print(f'{prediction["label"]}: {prediction["confidence"]:.2%}')
    except Exception as error:
        print(f"Classification failed: {error}")
