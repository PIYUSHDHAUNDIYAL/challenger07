
from src.worker.transcriber import InputTranscriber

processor = InputTranscriber()

image_url = "https://www.w3.org/People/mimasa/test/imgformat/img/w3c_home.jpg"

try:
    result = processor.do_english(
        input_type="image",
        image_url=image_url
    )

    print("\n--- IMAGE OCR + ENGLISH TRANSLATION ---")
    print(result)

except Exception as e:
    print("ERROR:", repr(e))