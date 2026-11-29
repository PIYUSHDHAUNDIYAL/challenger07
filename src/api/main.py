from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from supabase import create_client
import os
from dotenv import load_dotenv
from src.common.models import ComplaintIn

app = FastAPI()
load_dotenv()
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

@app.post("/intake")
async def intake(complaint: ComplaintIn):
    #Basic validation
    if complaint.input_type not in ["text","audio","image"]:
        raise HTTPException(status_code=400, detail="Invalid input_type")
    complaint_json = complaint.model_dump()
    complaint_json["processing_status"] = "pending"
    print(f"complaint_json : {complaint_json}")
    try:
        supabase.table("ai_complaint_enrichment").insert(complaint_json).execute()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok"}