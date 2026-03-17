#!/usr/bin/env python3
import requests
import json
import base64

# Test the enhanced attendance system
BASE_URL = "http://localhost:5000"

def test_login():
    """Test staff login"""
    print("Testing staff login...")
    data = {
        "username": "staff",
        "password": "staff123"
    }
    
    response = requests.post(f"{BASE_URL}/api/login", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.text}")
    return response.json() if response.status_code == 200 else None

def test_face_detection():
    """Test face detection with a sample image"""
    print("\nTesting face detection...")
    
    # Create a simple test image (1x1 pixel base64)
    test_image = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYnKSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCj/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAv/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwCdABmX/9k="
    
    data = {
        "image": test_image
    }
    
    response = requests.post(f"{BASE_URL}/api/detect_faces", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.text}")
    return response.json() if response.status_code == 200 else None

def main():
    print("Testing Enhanced Facial Recognition Attendance System")
    print("=" * 60)
    
    # Test login
    login_result = test_login()
    
    if login_result and login_result.get('success'):
        print("Login successful!")
        
        # Test face detection
        detection_result = test_face_detection()
        if detection_result:
            print("Face detection API working!")
            print(f"Detection result: {detection_result}")
        else:
            print("Face detection failed")
    else:
        print("Login failed")

if __name__ == "__main__":
    main()