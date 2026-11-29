import csv
import requests
import time
from pathlib import Path
from itertools import islice

# ============ CONFIG ============
API_URL = "http://localhost:8000/intake"
CSV_PATH = "data/complaints_with_area_priority.csv"   # change if needed
DELAY_SECONDS = 0.3                               # small delay between requests
# =================================

def build_payload(row: dict, input_type: str = "text") -> dict:
    """Build the JSON payload for the intake API."""
    payload = {
        "complaint_id": row["id"],                  # e.g. HIN001, AWA001
        "source": "mock_jansunwai",
        "input_type": input_type,
        "raw_text": None,
        "audio_url": None,
        "image_url": None,
    }

    if input_type == "text":
        payload["raw_text"] = row["transcript"]

    elif input_type == "audio":
        # Later: you can put a real URL or local path reference
        payload["audio_url"] = row.get("audio_file") or f"mock://audio/{row['id']}.wav"
        # Optional: still send transcript for debugging
        payload["raw_text"] = row["transcript"]

    elif input_type == "image":
        # Later: you can put a real image URL
        payload["image_url"] = f"mock://image/{row['id']}.jpg"
        payload["raw_text"] = row["transcript"]   # optional context

    return payload


def send_complaint(payload: dict) -> bool:
    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        if response.status_code == 200:
            print(f"✓ Sent  {payload['complaint_id']}  ({payload['input_type']})")
            return True
        else:
            print(f"✗ Failed {payload['complaint_id']} → {response.status_code} {response.text}")
            return False
    except Exception as e:
        print(f"✗ Error  {payload['complaint_id']} → {e}")
        return False


def main():
    csv_file = Path(CSV_PATH)
    if not csv_file.exists():
        print(f"CSV not found: {csv_file.resolve()}")
        return

    success = 0
    failed = 0

    with open(csv_file, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in islice(reader,4):
            # ---------- Change this line when you want audio/image ----------
            input_type = "text"          # "text" | "audio" | "image"
            # ------------------------------------------------------------------

            payload = build_payload(row, input_type=input_type)
            if send_complaint(payload):
                success += 1
            else:
                failed += 1

            time.sleep(DELAY_SECONDS)

    print("\n========== DONE ==========")
    print(f"Success: {success}")
    print(f"Failed:  {failed}")


if __name__ == "__main__":
    main()