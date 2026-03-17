"""
Debug script to check face recognition system
Helps identify why recognition might not be working
"""

import os
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO

def test_face_recognition_library():
    """Test if face_recognition library is available and working"""
    print("=== Testing face_recognition Library ===")
    
    try:
        import face_recognition
        print("✅ face_recognition library is available")
        
        # Test with a simple image
        # Create a test image
        test_image = np.zeros((400, 400, 3), dtype=np.uint8)
        test_image[:] = (100, 150, 200)  # Blue background
        
        # Add a simple face-like shape
        cv2.rectangle(test_image, (100, 100), (300, 300), (220, 180, 140), -1)  # Face
        cv2.circle(test_image, (160, 180), 15, (0, 0, 0), -1)  # Left eye
        cv2.circle(test_image, (240, 180), 15, (0, 0, 0), -1)  # Right eye
        cv2.rectangle(test_image, (190, 220), (210, 240), (0, 0, 0), -1)  # Nose
        cv2.rectangle(test_image, (180, 260), (220, 280), (0, 0, 0), -1)  # Mouth
        
        # Convert to RGB for face_recognition
        rgb_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
        
        # Test face detection
        face_locations = face_recognition.face_locations(rgb_image)
        print(f"Face detection test: found {len(face_locations)} faces")
        
        if len(face_locations) > 0:
            # Test face encoding
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            print(f"Face encoding test: created {len(face_encodings)} encodings")
            
            if len(face_encodings) > 0:
                print("✅ face_recognition library is working correctly")
                return True
            else:
                print("❌ Face encoding failed")
                return False
        else:
            print("⚠️  No faces detected in test image (expected)")
            return True
            
    except ImportError as e:
        print(f"❌ face_recognition library not available: {e}")
        print("   Install with: pip install face-recognition==1.3.0")
        return False
    except Exception as e:
        print(f"❌ Error with face_recognition: {e}")
        return False

def test_image_processing():
    """Test image processing and encoding"""
    print("\n=== Testing Image Processing ===")
    
    try:
        # Create a test image
        test_image = np.zeros((400, 400, 3), dtype=np.uint8)
        test_image[:] = (100, 150, 200)
        
        # Add face-like features
        cv2.rectangle(test_image, (100, 100), (300, 300), (220, 180, 140), -1)
        cv2.circle(test_image, (160, 180), 15, (0, 0, 0), -1)
        cv2.circle(test_image, (240, 180), 15, (0, 0, 0), -1)
        cv2.rectangle(test_image, (190, 220), (210, 240), (0, 0, 0), -1)
        cv2.rectangle(test_image, (180, 260), (220, 280), (0, 0, 0), -1)
        
        # Convert to base64 and back
        pil_image = Image.fromarray(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
        buffer = BytesIO()
        pil_image.save(buffer, format='JPEG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        # Decode back
        image_bytes = base64.b64decode(img_str)
        decoded_image = Image.open(BytesIO(image_bytes))
        decoded_array = np.array(decoded_image)
        
        print("✅ Image encoding/decoding works")
        print(f"Original shape: {test_image.shape}")
        print(f"Decoded shape: {decoded_array.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Image processing error: {e}")
        return False

def test_cadet_photo_processing():
    """Test processing of actual cadet photos"""
    print("\n=== Testing Cadet Photo Processing ===")
    
    # Check if cadet images directory exists
    cadet_dir = "static/cadet_images"
    if not os.path.exists(cadet_dir):
        print(f"❌ Cadet images directory not found: {cadet_dir}")
        return False
    
    # List cadet images
    image_files = [f for f in os.listdir(cadet_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"❌ No cadet images found in {cadet_dir}")
        print("   Make sure you've uploaded cadet photos")
        return False
    
    print(f"✅ Found {len(image_files)} cadet images:")
    for img_file in image_files:
        print(f"   - {img_file}")
    
    # Try to process one image
    try:
        img_path = os.path.join(cadet_dir, image_files[0])
        image = cv2.imread(img_path)
        
        if image is None:
            print(f"❌ Could not load image: {img_path}")
            return False
        
        print(f"✅ Successfully loaded image: {img_path}")
        print(f"   Image shape: {image.shape}")
        
        # Test face detection on real image
        try:
            import face_recognition
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_image)
            
            print(f"   Faces detected in image: {len(face_locations)}")
            
            if len(face_locations) > 0:
                print("✅ Face detection works on cadet image")
                return True
            else:
                print("⚠️  No faces detected in cadet image")
                print("   Possible issues:")
                print("   - Image quality too low")
                print("   - Face not clearly visible")
                print("   - Poor lighting in photo")
                return False
                
        except Exception as e:
            print(f"❌ Face detection error: {e}")
            return False
            
    except Exception as e:
        print(f"❌ Error processing cadet image: {e}")
        return False

def main():
    """Run all diagnostic tests"""
    print("=== Face Recognition Diagnostic Tool ===\n")
    
    tests = [
        ("face_recognition Library", test_face_recognition_library),
        ("Image Processing", test_image_processing),
        ("Cadet Photo Processing", test_cadet_photo_processing),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print('='*50)
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("DIAGNOSTIC SUMMARY")
    print('='*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:30} {status}")
    
    print(f"\nTests passed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All systems working! Face recognition should work.")
        print("If recognition still fails, try:")
        print("1. Use higher quality photos")
        print("2. Ensure good lighting during registration")
        print("3. Use front-facing, clear face photos")
    else:
        print("\n⚠️  Some issues found. Check the errors above.")
        print("\nCommon solutions:")
        print("1. Install face_recognition: pip install face-recognition==1.3.0")
        print("2. Upload clearer, higher quality photos")
        print("3. Ensure photos have good lighting")
        print("4. Use front-facing face photos")

if __name__ == "__main__":
    main()