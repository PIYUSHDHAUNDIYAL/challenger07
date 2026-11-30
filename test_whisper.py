
import os
import whisper
from deep_translator import GoogleTranslator, MyMemoryTranslator

# ==========================================
# 1. LOAD NORMAL WHISPER SMALL MODEL
# ==========================================

print("Loading Whisper Small model...")
model = whisper.load_model("small")
print("Whisper model loaded successfully!")


# ==========================================
# 2. TRANSLATION HELPER
# Google first, MyMemory fallback
# ==========================================

def translate_to_english(text, source_language="auto"):
    if not text.strip():
        return ""

    try:
        translated = GoogleTranslator(
            source=source_language,
            target="en"
        ).translate(text)

        if translated:
            return translated

    except Exception as e:
        print("Google Translator failed:", e)

    try:
        translated = MyMemoryTranslator(
            source="hi-IN",
            target="en-GB"
        ).translate(text)

        if translated:
            return translated

    except Exception as e:
        print("MyMemory Translator failed:", e)

    return "Translation failed. Please try again later."


# ==========================================
# 3. HINDI AUDIO: TRANSCRIPTION + TRANSLATION
# ==========================================

hindi_path = (
    "data/voice_dataset/voice dataset/hindi voice/"
    "WhatsApp Audio 2026-11-29 at 12.59.37 PM.mp4"
)

print("\n" + "=" * 60)
print("HINDI AUDIO TEST")
print("=" * 60)

if os.path.exists(hindi_path):
    hindi_result = model.transcribe(
        hindi_path,
        task="transcribe",
        language="hi",
        fp16=False
    )

    hindi_text = hindi_result["text"].strip()

    print("\nHindi transcription:")
    print(hindi_text)

    hindi_english = translate_to_english(
        hindi_text,
        source_language="hi"
    )

    print("\nEnglish translation:")
    print(hindi_english)

else:
    print("Hindi audio file not found:", hindi_path)


# ==========================================
# 4. ENGLISH AUDIO: TRANSCRIPTION
# ==========================================

english_path = (
    "data/voice_dataset/voice dataset/english voice/"
    "UPG035_en.wav"
)

print("\n" + "=" * 60)
print("ENGLISH AUDIO TEST")
print("=" * 60)

if os.path.exists(english_path):
    english_result = model.transcribe(
        english_path,
        task="transcribe",
        language="en",
        fp16=False
    )

    english_text = english_result["text"].strip()

    print("\nEnglish transcription:")
    print(english_text)

    # Already English: no translation needed
    print("\nEnglish text (unchanged):")
    print(english_text)

else:
    print("English audio file not found:", english_path)


# ==========================================
# 5. AWADHI AUDIO: TRANSCRIPTION + TRANSLATION
# ==========================================

awadhi_files = [
    "data/voice_dataset/voice dataset/awadhi voice/audio (1).wav",
    "data/voice_dataset/voice dataset/awadhi voice/audio (2).wav",
    "data/voice_dataset/voice dataset/awadhi voice/audio (3).wav",
    "data/voice_dataset/voice dataset/awadhi voice/audio (4).wav"
]

output_file = "awadhi_transcription_results.txt"

print("\n" + "=" * 60)
print("AWADHI AUDIO TEST")
print("=" * 60)

with open(output_file, "w", encoding="utf-8") as f:

    for audio_path in awadhi_files:
        print("\n" + "-" * 60)
        print("Audio file:", os.path.basename(audio_path))

        if not os.path.exists(audio_path):
            message = "Audio file not found: " + audio_path
            print(message)
            f.write(message + "\n\n")
            continue

        try:
            # Step 1: Audio -> text using normal Whisper
            awadhi_result = model.transcribe(
                audio_path,
                task="transcribe",
                language="hi",
                fp16=False
            )

            awadhi_text = awadhi_result["text"].strip()

            print("\nAwadhi transcription:")
            print(awadhi_text)

            # Step 2: Transcribed text -> English
            awadhi_english = translate_to_english(
                awadhi_text,
                source_language="auto"
            )

            print("\nEnglish translation:")
            print(awadhi_english)

            # Save both results
            f.write(f"Audio file: {audio_path}\n")
            f.write(f"Awadhi transcription: {awadhi_text}\n")
            f.write(f"English translation: {awadhi_english}\n")
            f.write("-" * 60 + "\n\n")

        except Exception as e:
            print("Error processing audio:", e)
            f.write(f"Audio file: {audio_path}\n")
            f.write(f"Error: {e}\n")
            f.write("-" * 60 + "\n\n")


# ==========================================
# 6. FINISHED
# ==========================================

print("\n" + "=" * 60)
print("ALL TESTS COMPLETED")
print("Awadhi results saved to:", output_file)
print("=" * 60)
