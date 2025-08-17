import requests
import time
import json

def test_original_whisper():
    print("🧪 Testing Original OpenAI Whisper Server")
    print("=" * 50)
    
    # Test server health first
    try:
        response = requests.get("http://localhost:8000/")
        print(f"✅ Server is running: {response.status_code}")
    except:
        print("❌ Server not running. Please start it with:")
        print("   cd backend")
        print("   source venv/bin/activate")
        print("   python -m uvicorn whisper_server:app --reload --host 0.0.0.0 --port 8000")
        return
    
    # Test with Hindi audio file
    print("\n🎵 Testing with Hindi audio file...")
    start_time = time.time()
    
    try:
        with open("kannada.mp3", "rb") as f:
            files = {"file": f}
            response = requests.post("http://localhost:8000/transcribe/", files=files)
        
        if response.status_code == 200:
            result = response.json()
            processing_time = time.time() - start_time
            
            print(f"✅ Success! Processing time: {processing_time:.2f} seconds")
            print(f"📝 Language detected: {result.get('language', 'unknown')}")
            print(f"🌐 English translation: {result.get('text', '')[:500]}...")
            print(f"🎯 Confidence: {result.get('confidence', 0):.2f}")
            
            print(f"\n📊 Performance Summary:")
            print(f"   - Model: large (2.9GB)")
            print(f"   - Processing time: {processing_time:.2f}s")
            print(f"   - Language: {result.get('language', 'unknown')}")
            print(f"   - Confidence: {result.get('confidence', 0):.2f}")
            
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

def compare_performance():
    print(f"\n🔄 Performance Comparison:")
    print(f"   Original Whisper (large): ~10-15 seconds expected")
    print(f"   Faster-Whisper (base): ~3-5 seconds expected")
    print(f"   Whisper.cpp (base): ~0.5 seconds expected")
    print(f"   Speed ranking: Whisper.cpp > Faster-Whisper > Original Whisper")

if __name__ == "__main__":
    test_original_whisper()
    compare_performance() 