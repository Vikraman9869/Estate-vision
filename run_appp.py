#!/usr/bin/env python3
"""
Minimal Room Classifier Launcher
"""

import os
import sys
import subprocess

def main():
    print("🏠 Minimal Room Classifier")
    print("=" * 30)
    
    # Change to the correct directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Check if model exists
    if not os.path.exists('room_classifier_resnet50.pth'):
        print("⚠️  Trained model not found!")
        print("🏋️  Training model first...")
        
        try:
            subprocess.check_call([sys.executable, 'train_model.py'])
            print("✅ Model training completed!")
        except subprocess.CalledProcessError:
            print("❌ Model training failed!")
            return
    
    # Start the minimal app
    print("🚀 Starting Minimal Room Classifier...")
    subprocess.call([sys.executable, '-m', 'streamlit', 'run', 'minimal_app.py'])

if __name__ == '__main__':
    main()
