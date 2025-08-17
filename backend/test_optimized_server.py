import requests
import time
import json

def test_optimized_server():
    print("🧪 Testing Optimized Faster-Whisper Server")
    print("=" * 50)
    
    # Test server health first
    try:
        response = requests.get("http://0.0.0.0:8000/")
        print(f"✅ Server is running: {response.status_code}")
        if response.status_code == 200:
            server_info = response.json()
            print(f"📋 Server info: {server_info.get('message', '')}")
    except:
        print("❌ Server not running. Please start it with:")
        print("   cd backend")
        print("   source venv/bin/activate")
        print("   python -m uvicorn optimized_faster_whisper_server:app --reload --host 0.0.0.0 --port 8000")
        return

    start_time = time.time()
    
    try:
        with open("Hindi_F_Sujata (1).mp3", "rb") as f:
            files = {"file": f}
            response = requests.post("http://localhost:8000/transcribe/", files=files)
        
        if response.status_code == 200:
            result = response.json()
            processing_time = time.time() - start_time
            
            print(f"✅ Success! Processing time: {processing_time:.2f} seconds")
            print(f"📝 Language detected: {result.get('language', 'unknown')}")
            print(f"📝 Original text: {result.get('original', '')[:100]}...")
            print(f"🌐 English translation: {result.get('english', '')[:100]}...")
            print(f"⏱️ Server processing time: {result.get('processing_time', 'unknown')}")
            
            print(f"\n📊 Performance Summary:")
            print(f"   - Model: base (142MB)")
            print(f"   - Total time: {processing_time:.2f}s")
            print(f"   - Language: {result.get('language', 'unknown')}")
            print(f"   - Language probability: {result.get('language_probability', 0):.2f}")
            print(f"   - Status: {result.get('status', 'unknown')}")
            
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

def compare_with_others():
    print(f"\n🔄 Performance Comparison:")
    print(f"   Optimized Faster-Whisper (base): ~3-5 seconds")
    print(f"   Original Whisper (large): ~10-15 seconds")
    print(f"   Whisper.cpp (base): ~0.5 seconds")
    print(f"   Speed ranking: Whisper.cpp > Faster-Whisper > Original Whisper")

def test_health_endpoint():
    print(f"\n🏥 Testing health endpoint...")
    try:
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            health = response.json()
            print(f"✅ Health check: {health}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Health check error: {e}")

if __name__ == "__main__":
    test_optimized_server()
    test_health_endpoint()
    compare_with_others() 