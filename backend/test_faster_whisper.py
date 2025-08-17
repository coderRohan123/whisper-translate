from faster_whisper import WhisperModel
import time

def test_faster_whisper():
    print("Loading Faster-Whisper model...")
    model = WhisperModel("medium", device="cpu", compute_type="int8")
    print("Testing with Spanish audio file...")
    start_time = time.time()
    
    # Test translation to English
    print("\n2. Translation to English:")
    segments_trans, info_trans = model.transcribe("opinions.mp3", task="translate",)
    english_text = " ".join([seg.text.strip() for seg in segments_trans])
    print(f"   Translation language: {info_trans.language}")
    print(f"   English translation: {english_text}")
    
    
    end_time = time.time()
    print(f"\n⏱️  Total time: {end_time - start_time:.2f} seconds")
    

if __name__ == "__main__":
    test_faster_whisper() 