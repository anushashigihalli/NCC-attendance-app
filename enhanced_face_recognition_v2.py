import os
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from datetime import datetime, timedelta
import json
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import threading
import time
import platform

class EnhancedFaceRecognitionV2:
    def __init__(self):
        self.model = None
        self.confidence_threshold = 0.5
        self.face_cascade = None
        self.knn_classifier = None
        self.faces_data = []
        self.labels = []
        self.face_embedding_data = {}
        self.data_dir = 'data'
        self.faces_data_file = os.path.join(self.data_dir, 'faces_data.pkl')
        self.labels_file = os.path.join(self.data_dir, 'labels.pkl')
        self.voice_enabled = True
        self.is_training = False
        
        # Create data directory if it doesn't exist
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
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
    
    def initialize_knn(self):
        """Initialize KNN classifier with existing data"""
        try:
            if os.path.exists(self.faces_data_file) and os.path.exists(self.labels_file):
                with open(self.faces_data_file, 'rb') as f:
                    self.faces_data = pickle.load(f)
                with open(self.labels_file, 'rb') as f:
                    self.labels = pickle.load(f)
                
                if len(self.faces_data) > 0 and len(self.labels) > 0:
                    self.knn_classifier = KNeighborsClassifier(n_neighbors=5)
                    self.knn_classifier.fit(self.faces_data, self.labels)
                    print(f"KNN classifier trained with {len(self.faces_data)} samples")
                    return True, f"KNN classifier loaded with {len(self.faces_data)} samples"
            return False, "No existing face data found for KNN training"
        except Exception as e:
            return False, f"Error initializing KNN: {str(e)}"
    
    def speak(self, text):
        """Add voice output functionality"""
        if not self.voice_enabled:
            return
            
        def voice_thread():
            try:
                if platform.system() == "Windows":
                    import win32com.client
                    speak = win32com.client.Dispatch("SAPI.SpVoice")
                    speak.Speak(text)
                else:
                    # For Linux/Mac, you could use espeak or festival
                    os.system(f'espeak "{text}"')
            except Exception as e:
                print(f"Voice output error: {e}")
        
        # Run voice output in a separate thread to avoid blocking
        threading.Thread(target=voice_thread, daemon=True).start()
    
    def capture_face_samples(self, cadet_name, cadet_id, sample_count=100):
        """Capture multiple face samples for training"""
        if self.face_cascade is None:
            success, message = self.load_opencv_cascade()
            if not success:
                return False, message
        
        try:
            video = cv2.VideoCapture(0)
            if not video.isOpened():
                return False, "Could not access camera"
            
            self.speak(f"Starting face capture for {cadet_name}")
            
            faces_data = []
            i = 0
            frame_count = 0
            
            print(f"Capturing {sample_count} face samples for {cadet_name}...")
            
            while len(faces_data) < sample_count:
                ret, frame = video.read()
                if not ret:
                    continue
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                
                for (x, y, w, h) in faces:
                    if len(faces_data) < sample_count and i % 10 == 0:
                        crop_img = frame[y:y+h, x:x+w, :]
                        resized_img = cv2.resize(crop_img, (50, 50))
                        faces_data.append(resized_img.flatten())  # Flatten for KNN
                    
                    # Draw rectangle and count
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, f"Samples: {len(faces_data)}/{sample_count}", 
                               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow(f"Face Capture - {cadet_name}", frame)
                cv2.waitKey(1)
                i += 1
                frame_count += 1
                
                # Break if no face detected for too long
                if frame_count > 300:  # ~10 seconds at 30fps
                    break
            
            video.release()
            cv2.destroyAllWindows()
            
            if len(faces_data) >= 30:  # Minimum samples needed
                # Store in memory for later saving
                cadet_key = f"{cadet_id}_{cadet_name}"
                self.face_embedding_data[cadet_key] = {
                    'faces': np.array(faces_data),
                    'label': cadet_name,
                    'cadet_id': cadet_id
                }
                
                self.speak(f"Face capture completed for {cadet_name}. {len(faces_data)} samples collected.")
                return True, f"Captured {len(faces_data)} face samples"
            else:
                return False, f"Insufficient face samples captured ({len(faces_data)}/{sample_count})"
                
        except Exception as e:
            return False, f"Error during face capture: {str(e)}"
    
    def save_face_data(self):
        """Save all collected face data to pickle files"""
        try:
            all_faces = []
            all_labels = []
            
            # Collect all face data
            for cadet_key, data in self.face_embedding_data.items():
                faces = data['faces']
                label = data['label']
                for face in faces:
                    all_faces.append(face)
                    all_labels.append(label)
            
            # Add to existing data if any
            if os.path.exists(self.faces_data_file):
                with open(self.faces_data_file, 'rb') as f:
                    existing_faces = pickle.load(f)
                with open(self.labels_file, 'rb') as f:
                    existing_labels = pickle.load(f)
                
                all_faces = np.vstack([existing_faces, all_faces]) if len(existing_faces) > 0 else np.array(all_faces)
                all_labels = existing_labels + all_labels if len(existing_labels) > 0 else all_labels
            else:
                all_faces = np.array(all_faces)
            
            # Save to files
            with open(self.faces_data_file, 'wb') as f:
                pickle.dump(all_faces, f)
            with open(self.labels_file, 'wb') as f:
                pickle.dump(all_labels, f)
            
            # Retrain KNN classifier
            if len(all_faces) > 0:
                self.knn_classifier = KNeighborsClassifier(n_neighbors=5)
                self.knn_classifier.fit(all_faces, all_labels)
                
                print(f"Saved {len(all_faces)} face samples to disk")
                return True, f"Successfully saved {len(all_faces)} face samples"
            else:
                return False, "No face data to save"
                
        except Exception as e:
            return False, f"Error saving face data: {str(e)}"
    
    def recognize_face_knn(self, image):
        """Recognize face using KNN classifier"""
        if self.knn_classifier is None:
            success, message = self.initialize_knn()
            if not success:
                return None, message
        
        if self.face_cascade is None:
            success, message = self.load_opencv_cascade()
            if not success:
                return None, message
        
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                return None, "No face detected"
            
            # Use the largest face
            largest_face = max(faces, key=lambda face: face[2] * face[3])
            x, y, w, h = largest_face
            
            # Extract and preprocess face
            crop_img = image[y:y+h, x:x+w, :]
            resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
            
            # Predict using KNN
            prediction = self.knn_classifier.predict(resized_img)
            probabilities = self.knn_classifier.predict_proba(resized_img)
            confidence = np.max(probabilities)
            
            predicted_name = prediction[0]
            
            return {
                'name': predicted_name,
                'confidence': confidence,
                'bbox': (x, y, w, h),
                'all_probabilities': probabilities[0].tolist()
            }, f"Face recognized: {predicted_name} (confidence: {confidence:.2f})"
            
        except Exception as e:
            return None, f"Error in face recognition: {str(e)}"
    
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
    
    def process_image_for_attendance(self, image_data, institute=None):
        """Process image data for attendance marking with hybrid approach"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert PIL to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Try YOLO first, fall back to OpenCV
            face_results, detection_message = self.detect_faces_yolo(image_cv)
            
            if not face_results:
                face_results, detection_message = self.detect_faces_opencv(image_cv)
            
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
            
            # Try KNN recognition if available
            recognition_result = None
            if self.knn_classifier is not None:
                try:
                    recognition_result, recognition_message = self.recognize_face_knn(image_cv)
                    if recognition_result:
                        cv2.putText(display_image, f'Name: {recognition_result["name"]}', 
                                   (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(display_image, f'Conf: {recognition_result["confidence"]:.2f}', 
                                   (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                except Exception as e:
                    print(f"KNN recognition error: {e}")
            
            return {
                'success': True,
                'message': f'{detection_message} with confidence {confidence:.2f}',
                'faces_detected': len(face_results),
                'confidence': confidence,
                'bbox': bbox,
                'processed_image': self.encode_image_to_base64(display_image),
                'face_region': self.encode_image_to_base64(self.extract_face_region(image_cv, bbox)),
                'recognition': recognition_result
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'Error processing image: {str(e)}',
                'faces_detected': 0
            }
    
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
            face_roi = cv2.resize(face_roi, (50, 50))
            
            # For KNN, we use the flattened pixel values
            embedding = face_roi.flatten().tolist()
            
            return {
                'success': True,
                'embedding': embedding,
                'method': 'knn_pixels',
                'bbox': bbox,
                'confidence': largest_face['confidence']
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'Error generating embedding: {str(e)}'
            }
    
    def recognize_face_from_db(self, image_data, institute):
        """Recognize face by comparing with stored cadet embeddings using KNN"""
        try:
            # Initialize KNN if not already done
            if self.knn_classifier is None:
                success, message = self.initialize_knn()
                if not success:
                    return None, f"KNN not available: {message}"
            
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Use KNN for recognition
            recognition_result, recognition_message = self.recognize_face_knn(image_cv)
            
            if not recognition_result:
                return None, recognition_message
            
            # Find cadet in database
            from app import Cadet
            cadet = Cadet.query.filter_by(name=recognition_result['name'], institute=institute, is_deleted=False).first()
            
            if cadet and recognition_result['confidence'] > 0.6:  # Confidence threshold
                return cadet, f"Face recognized: {recognition_result['name']} (confidence: {recognition_result['confidence']:.2f})"
            else:
                return None, f"No matching face found (best match: {recognition_result['name']}, confidence: {recognition_result['confidence']:.2f})"
                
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
enhanced_face_recognition_v2 = EnhancedFaceRecognitionV2()