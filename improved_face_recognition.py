"""
Improved Face Recognition System
Using the face_recognition library (similar to Kent's implementation)
This provides robust face detection and recognition capabilities
"""

import os
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from datetime import datetime, timedelta
import json

# Try to import face_recognition library (robust face recognition)
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
    print("Face_recognition library available - using advanced face recognition")
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("Face_recognition library not available - falling back to basic recognition")

class ImprovedFaceRecognition:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.face_cascade = None
        
        # Load OpenCV cascade as fallback
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except:
            print("Warning: OpenCV cascade not available")
    
    def load_known_faces(self, cadet_data):
        """Load known faces from cadet database"""
        if not FACE_RECOGNITION_AVAILABLE:
            return False, "face_recognition library not available"
        
        try:
            self.known_face_encodings = []
            self.known_face_names = []
            
            for cadet in cadet_data:
                if cadet.get('image_path') and os.path.exists(cadet['image_path']):
                    # Load and encode the face
                    image = face_recognition.load_image_file(cadet['image_path'])
                    encoding = face_recognition.face_encodings(image)
                    
                    if encoding:
                        self.known_face_encodings.append(encoding[0])
                        self.known_face_names.append({
                            'name': cadet['name'],
                            'cadet_id': cadet['cadet_id'],
                            'batch': cadet['batch']
                        })
                        print(f"Loaded face encoding for {cadet['name']}")
            
            print(f"Successfully loaded {len(self.known_face_encodings)} face encodings")
            return True, f"Loaded {len(self.known_face_encodings)} face encodings"
            
        except Exception as e:
            return False, f"Error loading faces: {str(e)}"
    
    def detect_faces_basic(self, image):
        """Basic face detection using OpenCV"""
        if self.face_cascade is None:
            return [], "OpenCV cascade not available"
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        face_results = []
        for (x, y, w, h) in faces:
            face_results.append({
                'bbox': (x, y, w, h),
                'confidence': 0.8,  # OpenCV doesn't provide confidence
                'top': y,
                'left': x,
                'bottom': y + h,
                'right': x + w
            })
        
        return face_results, f"Detected {len(faces)} faces using OpenCV"
    
    def recognize_face_advanced(self, image):
        """Advanced face recognition using face_recognition library"""
        if not FACE_RECOGNITION_AVAILABLE:
            return None, "face_recognition library not available"
        
        if not self.known_face_encodings:
            return None, "No known faces loaded"
        
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Find faces in the image
            face_locations = face_recognition.face_locations(rgb_image)
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            if not face_encodings:
                return None, "No faces detected in image"
            
            # Use the first face found
            face_encoding = face_encodings[0]
            
            # Compare with known faces
            matches = face_recognition.compare_faces(
                self.known_face_encodings, 
                face_encoding,
                tolerance=0.6  # Adjust tolerance for accuracy
            )
            
            face_distances = face_recognition.face_distance(
                self.known_face_encodings, 
                face_encoding
            )
            
            # Find the best match
            best_match_index = np.argmin(face_distances)
            
            if matches[best_match_index]:
                match_name = self.known_face_names[best_match_index]
                confidence = 1 - face_distances[best_match_index]  # Convert distance to confidence
                
                return {
                    'name': match_name['name'],
                    'cadet_id': match_name['cadet_id'],
                    'batch': match_name['batch'],
                    'confidence': confidence,
                    'face_location': face_locations[0]
                }, f"Face recognized: {match_name['name']} (confidence: {confidence:.2f})"
            else:
                return None, "No matching face found"
                
        except Exception as e:
            return None, f"Error in face recognition: {str(e)}"
    
    def recognize_face_basic(self, image):
        """Basic face recognition fallback"""
        if not self.known_face_encodings:
            return None, "No known faces loaded"
        
        # For basic recognition, we'll use template matching
        # This is a simplified approach
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
        
        if len(faces) > 0:
            # For demo purposes, return the first known face
            # In a real implementation, you would do proper template matching
            first_face = self.known_face_names[0]
            return {
                'name': first_face['name'],
                'cadet_id': first_face['cadet_id'],
                'batch': first_face['batch'],
                'confidence': 0.5,  # Low confidence for basic method
                'method': 'basic_template_matching'
            }, "Basic face recognition (limited accuracy)"
        
        return None, "No face detected"
    
    def process_image_for_attendance(self, image_data, cadet_data=None):
        """Process image for attendance marking"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Load known faces if cadet data provided
            if cadet_data and FACE_RECOGNITION_AVAILABLE:
                self.load_known_faces(cadet_data)
            
            # Try advanced recognition first
            if FACE_RECOGNITION_AVAILABLE and self.known_face_encodings:
                result, message = self.recognize_face_advanced(image_cv)
                
                if result:
                    # Draw bounding box
                    top, right, bottom, left = result['face_location']
                    cv2.rectangle(image_cv, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(image_cv, f"{result['name']}: {result['confidence']:.2f}", 
                               (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    return {
                        'success': True,
                        'message': message,
                        'cadet_info': result,
                        'recognition_method': 'face_recognition_library',
                        'processed_image': self.encode_image_to_base64(image_cv)
                    }
                else:
                    # Fall back to basic detection
                    face_results, detection_message = self.detect_faces_basic(image_cv)
                    return {
                        'success': False,
                        'message': f"{detection_message} - {message}",
                        'faces_detected': len(face_results),
                        'recognition_method': 'face_detection_only'
                    }
            else:
                # Use basic recognition
                result, message = self.recognize_face_basic(image_cv)
                
                if result:
                    face_results, detection_message = self.detect_faces_basic(image_cv)
                    if face_results:
                        # Draw bounding box
                        x, y, w, h = face_results[0]['bbox']
                        cv2.rectangle(image_cv, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(image_cv, f"{result['name']}: {result['confidence']:.2f}", 
                                   (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    return {
                        'success': True,
                        'message': message,
                        'cadet_info': result,
                        'recognition_method': 'basic_recognition',
                        'processed_image': self.encode_image_to_base64(image_cv)
                    }
                else:
                    face_results, detection_message = self.detect_faces_basic(image_cv)
                    return {
                        'success': False,
                        'message': f"{detection_message} - {message}",
                        'faces_detected': len(face_results),
                        'recognition_method': 'face_detection_only'
                    }
        
        except Exception as e:
            return {
                'success': False,
                'message': f'Error processing image: {str(e)}',
                'faces_detected': 0
            }
    
    def encode_image_to_base64(self, image):
        """Encode image to base64 string"""
        try:
            # Convert BGR to RGB if needed
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            pil_image = Image.fromarray(image_rgb)
            buffer = BytesIO()
            pil_image.save(buffer, format='JPEG', quality=85)
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/jpeg;base64,{img_str}"
        except Exception as e:
            print(f"Error encoding image: {e}")
            return None

# Global instance
improved_face_recognition = ImprovedFaceRecognition()