#!/usr/bin/env python3
"""
Player Re-Identification System - Frontend Launcher
==================================================

This script launches the Streamlit frontend for the Player Re-Identification System.

Usage:
    python run_frontend.py

Requirements:
    - streamlit
    - pandas
    - plotly
    - pyyaml
    - numpy
"""

import subprocess
import sys
import os
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'streamlit',
        'pandas', 
        'plotly',
        'pyyaml',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nInstall missing packages with:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    return True

def main():
    """Main function to launch the Streamlit frontend"""
    print("⚽ Player Re-Identification System - Frontend")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check if frontend app exists
    frontend_app = Path("frontend/streamlit_app.py")
    if not frontend_app.exists():
        print("❌ Frontend app not found at frontend/streamlit_app.py")
        print("Please ensure the frontend directory and files are created.")
        sys.exit(1)
    
    print("✅ Dependencies check passed")
    print("✅ Frontend app found")
    print("\n🚀 Launching Streamlit frontend...")
    print("📱 The app will open in your default web browser")
    print("🔗 If it doesn't open automatically, go to: http://localhost:8501")
    print("\n" + "=" * 50)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(frontend_app),
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\n👋 Frontend stopped by user")
    except Exception as e:
        print(f"❌ Error launching frontend: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 