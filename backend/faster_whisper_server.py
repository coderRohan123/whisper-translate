from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import tempfile
import os
import uvicorn
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Faster-Whisper Speech Translator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
logger.info("🔄 Loading Faster-Whisper model...")
model = WhisperModel("small", device="cpu", compute_type="int8")
logger.info("✅ Model loaded successfully")

@app.post("/translate")
async def translate_audio(file: UploadFile = File(...)):
    logger.info(f"📁 Received file: {file.filename}, size: {file.size} bytes")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
        logger.info(f"💾 Saved to temp file: {tmp_path}")
    
    try:
        logger.info("🎵 Starting Faster-Whisper translation...")
        segments_trans, info = model.transcribe(tmp_path, task="translate")
        english_text = " ".join([seg.text.strip() for seg in segments_trans])
        
        logger.info(f"✅ Translation completed: '{english_text}'")
        logger.info(f"📊 Language detected: {info.language} (confidence: {info.language_probability:.2f})")
        
        return {
            "translation": english_text,
            "language": info.language,
            "confidence": info.language_probability,
            "model": "faster-whisper-medium",
            "status": "success"
        }
    except Exception as e:
        logger.error(f"❌ Error during translation: {str(e)}")
        return {
            "error": str(e),
            "status": "error"
        }
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
            logger.info(f"��️ Cleaned up temp file: {tmp_path}")

@app.get("/")
async def root():
    return {
        "message": "Faster-Whisper Speech Translator API",
        "model": "medium",
        "endpoints": {
            "/translate": "POST - Translate audio to English",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "faster-whisper-medium"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
