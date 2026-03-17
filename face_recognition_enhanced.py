import os
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from datetime import datetime, timedelta
import json

class EnhancedFaceRecognition:
    def __init__(self):
        self.model = None
        self.confidence_threshold = 0.5
        self.face_cascade = None
        
    def load_yolo_model(self):
        """Load YOLO model for face detection (if available)"""
        try:
            from ultralytics import YOLO
            # Use pre-trained face detection model
            self.model = YOLO('yolov8n.pt')  # Lightweight model
            return True, "YOLO model loaded successfully!"
        except Exception as e:
            print(f"YOLO model not available: {e}")
            return False, "YOLO model not available"
    
    def load_opencv_cascade(self):
        """Load OpenCV Haar cascade for face detection as fallback"""
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            return True, "OpenCV cascade loaded successfully!"
        except Exception as e:
            return False, f"Error loading OpenCV cascade: {str(e)}"
    
    def detect_faces_opencv(self, image):
        """Detect faces using OpenCV Haar cascade"""
        if self.face_cascade is None:
            success, message = self.load_opencv_cascade()
            if not success:
                return [], message
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        # Convert to format similar to YOLO
        face_results = []
        for (x, y, w, h) in faces:
            # Add confidence based on detection quality
            confidence = 0.8  # OpenCV doesn't provide confidence, so we estimate
            face_results.append({
                'bbox': (x, y, w, h),
                'confidence': confidence,
                'class_id': 0,  # face class
                'class_name': 'face'
            })
        
        return face_results, f"Detected {len(faces)} faces using OpenCV"
    
    def detect_faces_yolo(self, image):
        """Detect faces using YOLO model"""
        if self.model is None:
            success, message = self.load_yolo_model()
            if not success:
                return self.detect_faces_opencv(image)
        
        try:
            # Run YOLO detection
            results = self.model(image)
            
            face_results = []
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes
                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                        confidence = float(boxes.conf[i])
                        class_id = int(boxes.cls[i])
                        
                        # Only consider faces (class 0 in COCO dataset)
                        if class_id == 0 and confidence >= self.confidence_threshold:
                            face_results.append({
                                'bbox': (x1, y1, x2 - x1, y2 - y1),  # x, y, w, h
                                'confidence': confidence,
                                'class_id': class_id,
                                'class_name': 'face'
                            })
            
            return face_results, f"Detected {len(face_results)} faces using YOLO"
        except Exception as e:
            print(f"YOLO detection error: {e}")
            return self.detect_faces_opencv(image)
    
    def extract_face_region(self, image, bbox):
        """Extract face region from image"""
        x, y, w, h = bbox
        face_region = image[y:y+h, x:x+w]
        return face_region
    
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
    
    def process_image_for_attendance(self, image_data, institute=None):
        """Process image data for attendance marking"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert PIL to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Detect faces
            face_results, detection_message = self.detect_faces_yolo(image_cv)
            
            if not face_results:
                return {
                    'success': False,
                    'message': 'No faces detected. Please ensure face is clearly visible.',
                    'faces_detected': 0,
                    'processed_image': self.encode_image_to_base64(image_cv)
                }
            
            # Process the largest face (most confident)
            largest_face = max(face_results, key=lambda x: x['confidence'])
            bbox = largest_face['bbox']
            confidence = largest_face['confidence']
            
            # Draw bounding box on image for feedback
            display_image = image_cv.copy()
            x, y, w, h = bbox
            cv2.rectangle(display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display_image, f'Face: {confidence:.2f}', 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            return {
                'success': True,
                'message': f'{detection_message} with confidence {confidence:.2f}',
                'faces_detected': len(face_results),
                'confidence': confidence,
                'bbox': bbox,
                'processed_image': self.encode_image_to_base64(display_image),
                'face_region': self.encode_image_to_base64(self.extract_face_region(image_cv, bbox))
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error processing image: {str(e)}',
                'faces_detected': 0
            }
    
    def get_face_embedding(self, image_data):
        """Get face embedding using OpenCV face descriptor"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Detect face
            face_results, message = self.detect_faces_opencv(image_cv)
            if not face_results:
                return {
                    'success': False,
                    'message': 'No face detected for embedding'
                }
            
            # Get the largest face
            largest_face = max(face_results, key=lambda x: x['confidence'])
            bbox = largest_face['bbox']
            x, y, w, h = bbox
            
            # Extract face region
            face_roi = image_cv[y:y+h, x:x+w]
            
            # Resize to standard size for consistency
            face_roi = cv2.resize(face_roi, (100, 100))
            
            # Create face descriptor using histogram
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            
            # Calculate histogram for each color channel
            hist_b = cv2.calcHist([face_roi], [0], None, [32], [0, 256])
            hist_g = cv2.calcHist([face_roi], [1], None, [32], [0, 256])
            hist_r = cv2.calcHist([face_roi], [2], None, [32], [0, 256])
            
            # Combine histograms into one descriptor
            combined_hist = np.concatenate([hist_b, hist_g, hist_r]).flatten()
            
            # Normalize the histogram
            combined_hist = combined_hist / (np.sum(combined_hist) + 1e-7)
            
            # Convert to list for JSON storage
            embedding_list = combined_hist.tolist()
            
            return {
                'success': True,
                'embedding': embedding_list,
                'method': 'opencv_histogram',
                'bbox': bbox,
                'confidence': largest_face['confidence']
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'Error generating embedding: {str(e)}'
            }
    
    def compare_faces(self, embedding1, embedding2, threshold=0.7):
        """Compare two face embeddings and return similarity score"""
        try:
            if not embedding1 or not embedding2:
                return 0.0
            
            # Convert to numpy arrays
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)
            
            # Calculate Euclidean distance
            distance = np.linalg.norm(emb1 - emb2)
            
            # Convert distance to similarity score (0-1, where 1 is perfect match)
            # Using a sigmoid-like function to normalize
            similarity = 1 / (1 + np.exp(distance))
            
            return similarity
        except Exception as e:
            print(f"Error comparing faces: {e}")
            return 0.0
    
    def recognize_face_from_db(self, image_data, institute):
        """Recognize face by comparing with stored cadet embeddings"""
        try:
            # Get the face embedding from the input image
            embedding_result = self.get_face_embedding(image_data)
            if not embedding_result['success']:
                return None, f"Could not extract face from image: {embedding_result['message']}"
            
            input_embedding = embedding_result['embedding']
            
            # Get all cadets for this institute
            from app import Cadet
            cadets = Cadet.query.filter_by(institute=institute, is_deleted=False).all()
            
            best_match = None
            best_similarity = 0.0
            best_cadet = None
            
            for cadet in cadets:
                if cadet.face_embedding:
                    try:
                        # Parse stored embedding
                        stored_embedding_data = json.loads(cadet.face_embedding)
                        stored_embedding = stored_embedding_data.get('embedding')
                        
                        if stored_embedding:
                            similarity = self.compare_faces(input_embedding, stored_embedding)
                            
                            if similarity > best_similarity:
                                best_similarity = similarity
                                best_cadet = cadet
                                
                    except Exception as e:
                        print(f"Error comparing with cadet {cadet.cadet_id}: {e}")
                        continue
            
            # Check if best match is above threshold
            if best_cadet and best_similarity > 0.6:  # Similarity threshold
                return best_cadet, f"Face recognized with {best_similarity:.2f} similarity"
            else:
                return None, f"No matching face found (best similarity: {best_similarity:.2f})"
                
        except Exception as e:
            return None, f"Error in face recognition: {str(e)}"
    
    def check_duplicate_attendance(self, cadet_id, institute, hours_threshold=24):
        """Check if attendance already marked within threshold hours"""
        from app import db, Attendance
        from datetime import datetime
        
        try:
            threshold_time = datetime.now() - timedelta(hours=hours_threshold)
            
            existing_attendance = Attendance.query.filter(
                Attendance.cadet_id == cadet_id,
                Attendance.institute == institute,
                Attendance.date >= threshold_time.date(),
                Attendance.time >= threshold_time.time()
            ).first()
            
            if existing_attendance:
                return True, f"Attendance already marked on {existing_attendance.date} at {existing_attendance.time}"
            return False, "No duplicate attendance found"
            
        except Exception as e:
            return False, f"Error checking duplicate: {str(e)}"


# Initialize the enhanced face recognition system
enhanced_face_recognition = EnhancedFaceRecognition()