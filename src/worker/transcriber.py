
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlretrieve
from io import BytesIO
import os

import requests
import numpy as np
from PIL import Image


class InputTranscriber:
    """Process text, audio, image, and image-plus-audio inputs."""

    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self._whisper_model = None
        self._ocr_reader = None

    def _get_whisper_model(self):
        if self._whisper_model is None:
            import whisper

            self._whisper_model = whisper.load_model(
                self.model_name
            )

        return self._whisper_model

    def _translate_text(self, text: str) -> str:
        """Translate text into English using Google, then MyMemory."""

        text = (text or "").strip()

        if not text:
            return ""

        # Attempt 1: Google Translator
        try:
            from deep_translator import GoogleTranslator

            result = GoogleTranslator(
                source="auto",
                target="en"
            ).translate(text)

            if result and result.strip():
                return result.strip()

        except Exception as exc:
            print(f"Google Translator failed: {exc}")

        # Attempt 2: MyMemory fallback
        try:
            from deep_translator import MyMemoryTranslator

            result = MyMemoryTranslator(
                source="auto",
                target="en"
            ).translate(text)

            if result and result.strip():
                return result.strip()

        except Exception as exc:
            print(f"MyMemory Translator failed: {exc}")

        raise RuntimeError(
            "Both Google Translator and MyMemory failed. "
            "Check your internet connection or try again later."
        )

    def _transcribe_audio(self, audio_url: str) -> str:
        """Transcribe audio and translate speech into English."""

        parsed = urlparse(audio_url)

        if parsed.scheme in ("http", "https"):
            suffix = Path(parsed.path).suffix or ".wav"

            with TemporaryDirectory() as temp_dir:
                audio_path = os.path.join(
                    temp_dir, f"audio{suffix}"
                )

                urlretrieve(audio_url, audio_path)

                result = self._get_whisper_model().transcribe(
                    audio_path,
                    task="translate",
                    fp16=False
                )

        else:
            audio_path = Path(audio_url).expanduser()

            if not audio_path.is_file():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_url}"
                )

            result = self._get_whisper_model().transcribe(
                str(audio_path),
                task="translate",
                fp16=False
            )

        text = result.get("text", "").strip()

        if not text:
            raise RuntimeError(
                "Whisper returned no transcription."
            )

        return text

    def _extract_image_text(
        self,
        image_path: str = None,
        image_url: str = None
    ) -> str:
        """Extract text from a local image or HTTP(S) URL."""

        if image_path:
            path = Path(image_path).expanduser()

            if not path.is_file():
                raise FileNotFoundError(
                    f"Image file not found: {image_path}"
                )

            with Image.open(path) as img:
                image = img.convert("RGB")

        elif image_url:
            parsed = urlparse(image_url)

            if parsed.scheme not in ("http", "https"):
                raise ValueError(
                    "image_url must be an HTTP(S) URL."
                )

            response = requests.get(
                image_url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=30
            )
            response.raise_for_status()

            with Image.open(BytesIO(response.content)) as img:
                image = img.convert("RGB")

        else:
            raise ValueError(
                "Provide image_path or image_url."
            )

        if self._ocr_reader is None:
            import easyocr

            self._ocr_reader = easyocr.Reader(
                ["en", "hi"],
                gpu=False
            )

        results = self._ocr_reader.readtext(
            np.array(image),
            detail=0
        )

        return " ".join(results).strip()

    def do_english(
        self,
        input_type: str,
        raw_text: str = None,
        audio_url: str = None,
        image_url: str = None,
        image_path: str = None
    ) -> str:
        """Process text, audio, image, or image-plus-audio."""

        kind = (input_type or "").strip().lower()

        # Text -> English
        if kind == "text":
            if raw_text is None:
                raise ValueError("raw_text is required.")

            return self._translate_text(raw_text)

        # Audio -> English speech translation
        if kind == "audio":
            if not audio_url:
                raise ValueError("audio_url is required.")

            return self._transcribe_audio(audio_url)

        # Image -> OCR text -> English
        if kind == "image":
            extracted_text = self._extract_image_text(
                image_path=image_path,
                image_url=image_url
            )

            if not extracted_text:
                return ""

            return self._translate_text(extracted_text)

        # Image + audio
        if kind == "image_audio":
            if not audio_url:
                raise ValueError(
                    "audio_url is required for image_audio."
                )

            if not image_path and not image_url:
                raise ValueError(
                    "Provide image_path or image_url "
                    "for image_audio."
                )

            image_text = self._extract_image_text(
                image_path=image_path,
                image_url=image_url
            )

            audio_text = self._transcribe_audio(audio_url)

            parts = []

            if image_text:
                translated_image = self._translate_text(
                    image_text
                )

                parts.append(
                    "Text from image: " + translated_image
                )

            if audio_text:
                parts.append(
                    "Voice transcript: " + audio_text
                )

            return "\n".join(parts)

        raise ValueError(
            "input_type must be text, audio, image, or image_audio."
        )
