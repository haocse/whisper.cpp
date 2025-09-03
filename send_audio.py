#!/usr/bin/env python3
import socket
import struct
import time
import sys
import subprocess
import threading

def capture_mic_audio(host='127.0.0.1', port=8080):
    """Capture real microphone audio and send to whisper-stream server"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    print(f"Capturing microphone audio and sending to {host}:{port}")
    print("Speak into your microphone...")
    
    # Use ffmpeg to capture microphone audio as float32 PCM at 16kHz
    cmd = [
        'ffmpeg',
        '-f', 'avfoundation',  # macOS audio input
        '-i', ':1',  # MacBook Pro Microphone (device index 1)
        '-ar', '16000',  # 16kHz sample rate
        '-ac', '1',  # Mono
        '-f', 'f32le',  # Float32 little-endian PCM
        '-loglevel', 'error',  # Reduce ffmpeg output
        '-'  # Output to stdout
    ]
    
    try:
        # Start ffmpeg process
        print("Starting ffmpeg...")
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        
        chunk_size = 1024 * 4  # 1024 samples * 4 bytes per float32
        bytes_sent = 0
        
        print("Reading audio data...")
        while True:
            # Read audio data from ffmpeg
            data = process.stdout.read(chunk_size)
            if not data:
                print("No more data from ffmpeg")
                break
                
            # Send raw float32 data directly
            sock.sendto(data, (host, port))
            bytes_sent += len(data)
            
            if bytes_sent % (chunk_size * 10) == 0:  # Print every ~640ms
                print(f"Sent {bytes_sent} bytes ({bytes_sent//4} samples)")
            
    except KeyboardInterrupt:
        print("\nStopping microphone capture...")
        if 'process' in locals():
            process.terminate()
    except Exception as e:
        print(f"Error: {e}")
        if 'process' in locals():
            stderr_output = process.stderr.read() if process.stderr else ""
            if stderr_output:
                print("ffmpeg stderr:", stderr_output.decode())
        print("Make sure ffmpeg is installed: brew install ffmpeg")
    finally:
        sock.close()
        if 'process' in locals():
            process.terminate()

if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    capture_mic_audio(host, port)