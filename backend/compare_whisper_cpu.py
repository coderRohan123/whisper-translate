#!/usr/bin/env python3
"""
Comprehensive comparison between whisper.cpp (CPU) and Faster-Whisper (CPU)
"""

import subprocess
import time
import os
from faster_whisper import WhisperModel

def test_whisper_cpp_cpu():
    """Test whisper.cpp using CPU only."""
    print("🧪 Testing whisper.cpp (CPU only)")
    print("=" * 50)
    
    whisper_cpp_path = "./whisper.cpp/build/bin/whisper-cli"
    model_path = "./whisper.cpp/models/ggml-medium.bin"
    audio_file = "turkey.mp3"
    
    if not os.path.exists(whisper_cpp_path):
        print(f"❌ whisper.cpp not found at: {whisper_cpp_path}")
        return None
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        return None
    
    start_time = time.time()
    
    try:
        # Run whisper.cpp with CPU only (-ng flag)
        cmd = [
            whisper_cpp_path,
            "-m", model_path,
            "-f", audio_file,
            "--translate",
            "-ng"  # Force CPU only
        ]
        
        print(f"   Running: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd="."
        )
        
        total_time = time.time() - start_time
        
        if result.returncode == 0:
            print(f"   ✅ Completed in {total_time:.3f}s")
            
            # Extract the translated text
            output_lines = result.stdout.split('\n')
            translated_lines = []
            
            for line in output_lines:
                if '-->' in line and ']' in line:
                    text_part = line.split(']')[-1].strip()
                    if text_part:
                        translated_lines.append(text_part)
            
            translated_text = ' '.join(translated_lines)
            print(f"   📄 Result: {translated_text[:100]}...")
            
            return {
                'time': total_time,
                'text': translated_text,
                'success': True
            }
        else:
            print(f"   ❌ Error: {result.stderr}")
            return None
            
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

def test_faster_whisper_cpu():
    """Test Faster-Whisper using CPU only."""
    print("\n🧪 Testing Faster-Whisper (CPU only)")
    print("=" * 50)
    
    audio_file = "turkey.mp3"
    
    if not os.path.exists(audio_file):
        print(f"❌ Audio file not found: {audio_file}")
        return None
    
    start_time = time.time()
    
    try:
        print("   Loading model...")
        # Use CPU only (device="cpu")
        model = WhisperModel("medium", device="cpu", compute_type="int8")
        
        print("   Transcribing...")
        segments, info = model.transcribe(
            audio_file,
            task="translate",
            beam_size=5,
            best_of=5
        )
        
        # Collect all segments
        translated_lines = []
        for segment in segments:
            translated_lines.append(segment.text.strip())
        
        total_time = time.time() - start_time
        translated_text = ' '.join(translated_lines)
        
        print(f"   ✅ Completed in {total_time:.3f}s")
        print(f"   📄 Result: {translated_text[:100]}...")
        print(f"   📊 Language: {info.language} (confidence: {info.language_probability:.2f})")
        
        return {
            'time': total_time,
            'text': translated_text,
            'success': True,
            'language': info.language,
            'confidence': info.language_probability
        }
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

def main():
    """Run the comparison."""
    print("🔍 WHISPER.CPP vs FASTER-WHISPER CPU COMPARISON")
    print("=" * 60)
    print()
    
    # Test whisper.cpp CPU
    whisper_cpp_result = test_whisper_cpp_cpu()
    
    # Test Faster-Whisper CPU
    faster_whisper_result = test_faster_whisper_cpu()
    
    # Comparison
    print("\n" + "=" * 60)
    print("📊 COMPARISON RESULTS")
    print("=" * 60)
    
    if whisper_cpp_result and faster_whisper_result:
        wc_time = whisper_cpp_result['time']
        fw_time = faster_whisper_result['time']
        
        print(f"whisper.cpp (CPU):     {wc_time:.3f}s")
        print(f"Faster-Whisper (CPU):  {fw_time:.3f}s")
        print()
        
        if wc_time < fw_time:
            speedup = fw_time / wc_time
            print(f"🏆 whisper.cpp is {speedup:.2f}x FASTER than Faster-Whisper")
        else:
            speedup = wc_time / fw_time
            print(f"🏆 Faster-Whisper is {speedup:.2f}x FASTER than whisper.cpp")
        
        print()
        print("📝 Text Quality Comparison:")
        print(f"whisper.cpp:     {whisper_cpp_result['text'][:150]}...")
        print(f"Faster-Whisper:  {faster_whisper_result['text'][:150]}...")
        
    elif whisper_cpp_result:
        print("✅ whisper.cpp (CPU) completed successfully")
        print("❌ Faster-Whisper (CPU) failed")
    elif faster_whisper_result:
        print("❌ whisper.cpp (CPU) failed")
        print("✅ Faster-Whisper (CPU) completed successfully")
    else:
        print("❌ Both tests failed")

if __name__ == "__main__":
    main() 