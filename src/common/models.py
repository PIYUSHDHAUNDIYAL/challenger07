from pydantic import BaseModel

class ComplaintIn(BaseModel):
    complaint_id: str
    source: str
    input_type: str #text,voice,image
    raw_text: str | None = None
    audio_url: str | None = None
    image_url: str | None = None
