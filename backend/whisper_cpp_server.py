from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os
import subprocess
import json
import time
import logging
import uvicorn

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Whisper.cpp Speech Translator", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Whisper.cpp configuration
WHISPER_CPP_PATH = os.path.join(os.path.dirname(__file__), "whisper.cpp")
MODEL_PATH = os.path.join(WHISPER_CPP_PATH, "models/ggml-medium.bin")
WHISPER_CLI = os.path.join(WHISPER_CPP_PATH, "build/bin/whisper-cli")

@app.post("/translate")
async def translate_audio(file: UploadFile = File(...)):
    start_time = time.time()
    
    logger.info(f"📁 Received file: {file.filename}, size: {file.size} bytes")
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        content = await file.read()
        tmp.write(content)
        input_path = tmp.name
        logger.info(f"💾 Saved to temp file: {input_path}, size: {len(content)} bytes")

    try:
        # Run whisper.cpp CLI command with translation
        logger.info("🎵 Starting Whisper.cpp translation...")
        
        cmd = [
            WHISPER_CLI,
            "-m", MODEL_PATH,
            "-f", input_path,
            "--translate"  # This translates to English
        ]
        
        logger.info(f"🔧 Running command: {' '.join(cmd)}")
        
        # Run the command and capture output
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        
        processing_time = time.time() - start_time
        
        if result.returncode == 0:
            # Parse the output
            output_lines = result.stdout.strip().split('\n')
            
            # Debug: Log the raw output and stderr
            logger.info(f"🔍 Raw whisper.cpp stdout ({len(output_lines)} lines):")
            for i, line in enumerate(output_lines):
                logger.info(f"   Line {i}: '{line}'")
            
            if result.stderr:
                logger.info(f"🔍 Raw whisper.cpp stderr:")
                stderr_lines = result.stderr.strip().split('\n')
                for i, line in enumerate(stderr_lines):
                    logger.info(f"   Stderr {i}: '{line}'")
            
            # Extract translated text
            translated_lines = []
            for line in output_lines:
                # Look for timestamp format: [00:00:00.000 --> 00:00:04.000] text
                if '-->' in line and ']' in line:
                    # Extract text after the closing bracket
                    parts = line.split(']', 1)
                    if len(parts) > 1:
                        text_part = parts[1].strip()
                        if text_part:
                            translated_lines.append(text_part)
                            logger.info(f"📝 Found translation line: '{text_part}'")
            
            translation = ' '.join(translated_lines)
            
            logger.info(f"✅ Whisper.cpp translation completed in {processing_time:.2f}s")
            logger.info(f"📝 Translation: '{translation}'")
            
            return {
                "translation": translation,
                "processing_time": f"{processing_time:.2f} seconds",
                "model": "whisper.cpp-medium",
                "status": "success"
            }
        else:
            logger.error(f"❌ Whisper.cpp failed: {result.stderr}")
            return {
                "error": f"Whisper.cpp failed: {result.stderr}",
                "status": "error"
            }
            
    except Exception as e:
        logger.error(f"❌ Error during translation: {str(e)}")
        return {
            "error": str(e),
            "status": "error"
        }
    finally:
        # Clean up temporary file
        if os.path.exists(input_path):
            os.unlink(input_path)
            logger.info(f"🗑️ Cleaned up temp file: {input_path}")

@app.get("/")
async def root():
    return {
        "message": "Whisper.cpp Ultra-Fast Speech Translator API",
        "model": "medium",
        "endpoints": {
            "/translate": "POST - Translate audio to English",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "whisper.cpp-medium"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
