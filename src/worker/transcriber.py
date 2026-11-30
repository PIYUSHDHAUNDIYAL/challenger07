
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
            try:
                import whisper
            except ImportError as exc:
                raise RuntimeError(
                    "Install openai-whisper first."
                ) from exc

            self._whisper_model = whisper.load_model(
                self.model_name
            )

        return self._whisper_model

    def _translate_text(self, text: str) -> str:
        """Translate text to English."""
        text = (text or "").strip()

        if not text:
            return ""

        try:
            from deep_translator import GoogleTranslator
            from deep_translator.exceptions import TooManyRequests

            result = GoogleTranslator(
                source="auto",
                target="en"
            ).translate(text)

            if not result:
                raise RuntimeError("Translation returned no result.")

            return result.strip()

        except TooManyRequests as exc:
            raise RuntimeError(
                "Google Translator rate-limited the request. "
                "Try again later."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Text translation failed: {exc}"
            ) from exc

    def _transcribe_audio(self, audio_url: str) -> str:
        """Translate speech into English using Whisper."""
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
                    task="translate"
                )
        else:
            audio_path = Path(audio_url).expanduser()

            if not audio_path.is_file():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_url}"
                )

            result = self._get_whisper_model().transcribe(
                str(audio_path),
                task="translate"
            )

        text = result.get("text", "").strip()

        if not text:
            raise RuntimeError("Whisper returned no transcription.")

        return text

    def _extract_image_text(self, image_url: str) -> str:
        """Extract Hindi or English text from an image URL."""
        if not image_url:
            raise ValueError("image_url is required.")

        parsed = urlparse(image_url)

        if parsed.scheme not in ("http", "https"):
            raise ValueError("image_url must be an HTTP(S) URL.")

        response = requests.get(image_url, timeout=30)
        response.raise_for_status()

        image = Image.open(
            BytesIO(response.content)
        ).convert("RGB")

        if self._ocr_reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise RuntimeError(
                    "Install easyocr first."
                ) from exc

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
        image_url: str = None
    ) -> str:
        """
        Return processed text.

        input_type: text, audio, image, or image_audio
        raw_text: complaint text
        audio_url: local audio path or HTTP(S) URL
        image_url: HTTP(S) image URL
        """
        kind = input_type.strip().lower()

        if kind == "text":
            if raw_text is None:
                raise ValueError("raw_text is required.")
            return self._translate_text(raw_text)

        if kind == "audio":
            if not audio_url:
                raise ValueError("audio_url is required.")
            return self._transcribe_audio(audio_url)

        if kind == "image":
            extracted_text = self._extract_image_text(image_url)

            if not extracted_text:
                return ""

            return self._translate_text(extracted_text)

        if kind == "image_audio":
            if not audio_url or not image_url:
                raise ValueError(
                    "Both image_url and audio_url are required."
                )

            image_text = self._extract_image_text(image_url)
            audio_text = self._transcribe_audio(audio_url)

            parts = []

            if image_text:
                parts.append("Text from image: " + image_text)

            if audio_text:
                parts.append("Voice transcript: " + audio_text)

            return "\n".join(parts)

        raise ValueError(
            "input_type must be text, audio, image, or image_audio."
        )