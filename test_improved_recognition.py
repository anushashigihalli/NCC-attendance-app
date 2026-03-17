#!/usr/bin/env python3
"""
Test script for improved face recognition system
Tests the face_recognition library integration
"""

import sys
import os

def test_face_recognition_library():
    """Test if face_recognition library is available and working"""
    try:
        import face_recognition
        print("✅ face_recognition library is available")
        
        # Test basic functionality
        import cv2
        import numpy as np
        
        # Create a test image (simple colored rectangle)
        test_image = np.zeros((200, 200, 3), dtype=np.uint8)
        test_image[:] = (100, 150, 200)  # Blue background
        
        # Test face detection (will likely not find faces, but tests the pipeline)
        rgb_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_image)
        
        print(f"✅ Face detection test completed - found {len(face_locations)} faces (expected 0 for test image)")
        print("✅ face_recognition library is working correctly")
        return True
        
    except ImportError as e:
        print(f"❌ face_recognition library not available: {e}")
        print("   Install with: pip install face-recognition==1.3.0")
        return False
    except Exception as e:
        print(f"❌ Error testing face_recognition: {e}")
        return False

def test_improved_recognition():
    """Test the improved recognition system"""
    try:
        from improved_face_recognition import improved_face_recognition
        print("✅ improved_face_recognition module loaded successfully")
        
        # Test initialization
        if hasattr(improved_face_recognition, 'known_face_encodings'):
            print("✅ Face recognition system initialized")
            return True
        else:
            print("❌ Face recognition system not properly initialized")
            return False
            
    except ImportError as e:
        print(f"❌ improved_face_recognition module not available: {e}")
        return False
    except Exception as e:
        print(f"❌ Error testing improved recognition: {e}")
        return False

def test_app_imports():
    """Test if the app can import all modules"""
    try:
        from face_recognition_enhanced import enhanced_face_recognition
        print("✅ Basic face recognition module available")
        
        # Test if improved recognition is available
        try:
            from improved_face_recognition import improved_face_recognition
            print("✅ Improved face recognition module available")
            return True
        except ImportError:
            print("⚠️  Improved face recognition not available (will use basic)")
            return True
            
    except ImportError as e:
        print(f"❌ Basic face recognition not available: {e}")
        return False

def main():
    """Run all tests"""
    print("=== Testing Improved Face Recognition System ===\n")
    
    tests = [
        ("Face Recognition Library", test_face_recognition_library),
        ("Improved Recognition Module", test_improved_recognition),
        ("App Imports", test_app_imports),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n--- Testing {test_name} ---")
        try:
            result = test_func()
            if result:
                passed += 1
            print(f"Result: {'PASSED' if result else 'FAILED'}")
        except Exception as e:
            print(f"Result: ERROR - {str(e)}")
    
    print(f"\n=== Test Summary ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Improved face recognition system is ready.")
        print("\nNext steps:")
        print("1. Run: python app.py")
        print("2. Open: http://localhost:5000")
        print("3. Test face recognition with clear photos")
    else:
        print("⚠️  Some tests failed. Check the error messages above.")
        print("\nTo fix:")
        print("1. Install face_recognition: pip install face-recognition==1.3.0")
        print("2. Restart the application")
    
    return passed == total

if __name__ == "__main__":
    main()