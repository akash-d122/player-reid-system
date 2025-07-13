#!/usr/bin/env python3
"""
Test script for the Player Re-Identification System Frontend
===========================================================

This script tests the frontend components to ensure they work correctly.
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("🧪 Testing imports...")
    
    try:
        import streamlit as st
        print("✅ Streamlit imported successfully")
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✅ Pandas imported successfully")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        import plotly.express as px
        print("✅ Plotly imported successfully")
    except ImportError as e:
        print(f"❌ Plotly import failed: {e}")
        return False
    
    try:
        import yaml
        print("✅ PyYAML imported successfully")
    except ImportError as e:
        print(f"❌ PyYAML import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    return True

def test_frontend_files():
    """Test if frontend files exist"""
    print("\n📁 Testing frontend files...")
    
    files_to_check = [
        "frontend/streamlit_app.py",
        "frontend/README.md",
        "run_frontend.py"
    ]
    
    all_exist = True
    for file_path in files_to_check:
        if os.path.exists(file_path):
            print(f"✅ {file_path} exists")
        else:
            print(f"❌ {file_path} missing")
            all_exist = False
    
    return all_exist

def test_config_files():
    """Test if configuration files exist"""
    print("\n⚙️ Testing configuration files...")
    
    config_files = [
        "configs/player_reid.yaml",
        "configs/config.yaml"
    ]
    
    config_exists = False
    for config_file in config_files:
        if os.path.exists(config_file):
            print(f"✅ {config_file} exists")
            config_exists = True
        else:
            print(f"⚠️ {config_file} missing")
    
    return config_exists

def test_experiment_files():
    """Test if experiment results exist"""
    print("\n📊 Testing experiment files...")
    
    experiment_files = [
        "experiments/metrics.csv",
        "experiments/summary_comprehensive_mot_metrics.csv"
    ]
    
    results_exist = False
    for exp_file in experiment_files:
        if os.path.exists(exp_file):
            print(f"✅ {exp_file} exists")
            results_exist = True
        else:
            print(f"ℹ️ {exp_file} missing (will be created after first run)")
    
    return results_exist

def test_streamlit_app():
    """Test if the Streamlit app can be imported"""
    print("\n🚀 Testing Streamlit app...")
    
    try:
        # Add frontend directory to path
        sys.path.insert(0, str(Path(__file__).parent / "frontend"))
        
        # Try to import the app
        import streamlit_app
        print("✅ Streamlit app imported successfully")
        
        # Test if main function exists
        if hasattr(streamlit_app, 'main'):
            print("✅ Main function found")
        else:
            print("❌ Main function not found")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Streamlit app import failed: {e}")
        return False

def main():
    """Run all tests"""
    print("⚽ Player Re-Identification System - Frontend Test")
    print("=" * 55)
    
    tests = [
        ("Imports", test_imports),
        ("Frontend Files", test_frontend_files),
        ("Configuration Files", test_config_files),
        ("Experiment Files", test_experiment_files),
        ("Streamlit App", test_streamlit_app)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 55)
    print("📋 Test Summary:")
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n🎯 Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Frontend is ready to use.")
        print("\n🚀 To launch the frontend, run:")
        print("   python run_frontend.py")
        print("   or")
        print("   streamlit run frontend/streamlit_app.py")
    else:
        print("⚠️ Some tests failed. Please fix the issues before using the frontend.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 