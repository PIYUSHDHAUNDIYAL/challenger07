
from src.worker.image_classifier import GrievanceImageClassifier

classifier = GrievanceImageClassifier()

image_url = input("Enter a public image URL: ")

try:
    result = classifier.classify(image_url)
    print(result)
except Exception as error:
    print("Classification failed:", error)