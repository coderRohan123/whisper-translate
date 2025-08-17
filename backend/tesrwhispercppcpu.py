#!/usr/bin/env python3
"""
Test whisper.cpp with translate flag
"""

import subprocess
import time
import os

def testwithtranslate():
    print("🧪 Testing whisper.cpp WITHOUT translate flag")
    print("=" * 50)
    
    cmd = [
        "./whisper.cpp/build/bin/whisper-cli",
        "-m", "./whisper.cpp/models/ggml-medium.bin",
        "-f", "hindi.mp3",
        "-ng",# CPU only
        "--translate",
        "-l","auto",
         "-t", "4"  # 4 threads
    ]
    
    print(f"Running: {' '.join(cmd)}")
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    total_time = time.time() - start_time
    
    if result.returncode == 0:
        print(f"✅ Completed in {total_time:.2f} seconds")
        print(f"📄 Output: {result.stdout}")
    else:
        print(f"❌ Error: {result.stderr}")

if __name__ == "__main__":
    testwithtranslate()