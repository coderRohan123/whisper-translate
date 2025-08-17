try:
    from fastapi import FastAPI, UploadFile, File, WebSocket
except ImportError:
    print("Error: fastapi is not installed. Please install it with: pip install fastapi")
    exit(1)
try:
    import whisper
except ImportError:
    print("Error: whisper is not installed. Please install it with: pip install openai-whisper")
    exit(1)

import tempfile
import os
import logging
import numpy as np
from pydub import AudioSegment
from starlette.websockets import WebSocketDisconnect

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model = whisper.load_model("medium")

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Or ["http://localhost:3000"] for more security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def has_speech(audio_path, min_volume_threshold=0.01, min_duration=0.5):
    """Check if audio file contains actual speech above volume threshold"""
    try:
        audio = AudioSegment.from_file(audio_path)
        
        # Convert to numpy array for analysis
        audio_data = np.array(audio.get_array_of_samples())
        if audio.channels == 2:
            audio_data = audio_data.reshape((-1, 2)).mean(axis=1)
        
        # Normalize audio data
        audio_data = audio_data.astype(np.float32) / np.max(np.abs(audio_data)) if np.max(np.abs(audio_data)) > 0 else audio_data.astype(np.float32)
        
        # Calculate RMS volume
        rms = np.sqrt(np.mean(audio_data**2))
        
        # Check if volume is above threshold and audio is long enough
        duration = len(audio) / 1000.0  # Convert to seconds
        
        logger.info(f"🔊 Audio analysis: RMS={rms:.4f}, Duration={duration:.2f}s, Threshold={min_volume_threshold}")
        
        return rms > min_volume_threshold and duration > min_duration
        
    except Exception as e:
        logger.error(f"❌ Error analyzing audio: {e}")
        return True  # Process anyway if analysis fails

@app.post("/transcribe/")
async def transcribe_audio(file: UploadFile = File(...)):
    logger.info(f"📁 Received file: {file.filename}, size: {file.size} bytes, type: {file.content_type}")
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
        logger.info(f"💾 Saved to temp file: {tmp_path}, size: {len(content)} bytes")

    try:
        # Check if audio contains speech before processing
        if not has_speech(tmp_path):
            logger.info("🔇 No speech detected, skipping transcription")
            return {"text": "", "language": "silence", "skipped": True}
        
        logger.info("🎵 Starting Whisper translation...")
        
        # Get English translation directly (skip original transcription)
        result_translate = model.transcribe(tmp_path, task="translate", fp16=False)
        english_text = result_translate.get("text", "").strip()
        language = result_translate.get("language", "unknown")
        
        logger.info(f"🌍 Detected language: {language}")
        logger.info(f"🌐 English translation: '{english_text}'")
        
        # Filter out very short or meaningless translations
        if len(english_text) < 3:
            logger.info("⚠️ Translation too short, filtering out")
            return {"text": "", "language": language, "filtered": True}
        
        # Common whisper hallucinations to filter out
        hallucinations = [
            "thank you", "thanks for watching", "subscribe", "like and subscribe",
            "you", "the", "a", "and", "or", "of", "to", "in", "is", "it",
            "bye", "goodbye", "see you", "..."
        ]
        
        if english_text.lower().strip() in hallucinations:
            logger.info("🚫 Filtered out hallucination/common phrase")
            return {"text": "", "language": language, "hallucination": True}
        
        logger.info(f"✅ Valid translation: '{english_text}'")
        
        return {
            "text": english_text,  # English translation only
            "language": language,
            "confidence": result_translate.get("confidence", 0)
        }
        
    except Exception as e:
        logger.error(f"❌ Error during transcription: {str(e)}")
        return {"text": "", "error": str(e)}
    finally:
        # Clean up the temporary file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
            logger.info(f"🗑️ Cleaned up temp file: {tmp_path}")

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection accepted for real-time transcription.")
    try:
        while True:
            try:
                data = await websocket.receive_bytes()
            except WebSocketDisconnect:
                logger.info("WebSocket disconnected by client.")
                break
            logger.info(f"Received audio chunk of size {len(data)} bytes via WebSocket.")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            try:
                result = model.transcribe(tmp_path, task="translate")
                text = result.get("text", "").strip()
                logger.info(f"WebSocket transcription result: {text}")
                await websocket.send_text(text)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
