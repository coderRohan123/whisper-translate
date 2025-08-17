#!/usr/bin/env python3
"""
Test script for whisper.cpp using the command line tool.
This tests the actual whisper.cpp implementation you have working.
"""

import subprocess
import time
import os
import tempfile

def test_whisper_cpp():
    """Test whisper.cpp using the command line tool."""
    
    print("🧪 Testing whisper.cpp Command Line Tool")
    print("=" * 50)
    
    # Check if whisper.cpp is available
    whisper_cpp_path = "./whisper.cpp/build/bin/whisper-cli"
    model_path = "./whisper.cpp/models/ggml-medium.bin"
    
    if not os.path.exists(whisper_cpp_path):
        print(f"❌ whisper.cpp not found at: {whisper_cpp_path}")
        print("Make sure you've built whisper.cpp: cd whisper.cpp && make")
        return
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Download the medium model first")
        return
    
    print("✅ whisper.cpp found and ready")
    
    # Test files
    test_files = [
        "opinions.mp3"
    ]
    
    # Filter to only existing files
    existing_files = [f for f in test_files if os.path.exists(f)]
    print(f"📁 Found {len(existing_files)} test files: {existing_files}")
    print()
    
    for audio_file in existing_files:
        print(f"🎵 Processing: {audio_file}")
        print("-" * 40)
        
        start_time = time.time()
        
        try:
            # Run whisper.cpp command
            cmd = [
                whisper_cpp_path,
                "-m", model_path,
                "-f", audio_file,
                "--translate",
                "-l","auto",
            ]
            
            print(f"   Running: {' '.join(cmd)}")
            
            # Run the command and capture output
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd="."
            )
            
            total_time = time.time() - start_time
            
            if result.returncode == 0:
                print(f"   ✅ Translation completed in {total_time:.3f}s")
                
                # Extract the translated text from output
                output_lines = result.stdout.split('\n')
                translated_lines = []
                
                for line in output_lines:
                    if '-->' in line and ']' in line:
                        # Extract text after timestamp
                        text_part = line.split(']')[-1].strip()
                        if text_part:
                            translated_lines.append(text_part)
                
                translated_text = ' '.join(translated_lines)
                
                print(f"   📄 TRANSLATED ENGLISH TEXT:")
                print("   " + "=" * 35)
                print(f"   {translated_text}")
                print("   " + "=" * 35)
                
            else:
                print(f"   ❌ Error: {result.stderr}")
                
        except Exception as e:
            print(f"   ❌ Error processing {audio_file}: {e}")
        
        print()
        print("=" * 50)
        print()

if __name__ == "__main__":
    test_whisper_cpp() 