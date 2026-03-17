import os
import cv2
import numpy as np
import threading
import time
import json
import pickle
from datetime import datetime
from sklearn.neighbors import KNeighborsClassifier
from enhanced_face_recognition_v2 import enhanced_face_recognition_v2

class BackgroundFaceProcessor:
    def __init__(self):
        self.is_capturing = False
        self.is_training = False
        self.capture_thread = None
        self.training_thread = None
        self.capture_status = {
            'active': False,
            'cadet_name': '',
            'cadet_id': '',
            'progress': 0,
            'total_samples': 100,
            'message': '',
            'error': None
        }
        self.training_status = {
            'active': False,
            'progress': 0,
            'message': '',
            'error': None
        }
        
    def start_face_capture(self, cadet_name, cadet_id, sample_count=100):
        """Start background face capture for a cadet"""
        if self.is_capturing:
            return False, "Face capture already in progress"
        
        self.capture_status = {
            'active': True,
            'cadet_name': cadet_name,
            'cadet_id': cadet_id,
            'progress': 0,
            'total_samples': sample_count,
            'message': f"Starting face capture for {cadet_name}...",
            'error': None
        }
        
        self.capture_thread = threading.Thread(
            target=self._capture_face_samples_worker,
            args=(cadet_name, cadet_id, sample_count),
            daemon=True
        )
        self.capture_thread.start()
        
        return True, f"Face capture started for {cadet_name}"
    
    def stop_face_capture(self):
        """Stop the current face capture process"""
        self.is_capturing = False
        self.capture_status['active'] = False
        self.capture_status['message'] = "Face capture stopped by user"
        
    def _capture_face_samples_worker(self, cadet_name, cadet_id, sample_count):
        """Worker function for background face capture"""
        self.is_capturing = True
        
        try:
            # Initialize face cascade if not already done
            if enhanced_face_recognition_v2.face_cascade is None:
                success, message = enhanced_face_recognition_v2.load_opencv_cascade()
                if not success:
                    self.capture_status['error'] = message
                    self.capture_status['active'] = False
                    self.is_capturing = False
                    return
            
            video = cv2.VideoCapture(0)
            if not video.isOpened():
                self.capture_status['error'] = "Could not access camera"
                self.capture_status['active'] = False
                self.is_capturing = False
                return
            
            faces_data = []
            i = 0
            frame_count = 0
            
            enhanced_face_recognition_v2.speak(f"Starting face capture for {cadet_name}")
            self.capture_status['message'] = f"Capturing face samples for {cadet_name}..."
            
            while len(faces_data) < sample_count and self.is_capturing:
                ret, frame = video.read()
                if not ret:
                    continue
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = enhanced_face_recognition_v2.face_cascade.detectMultiScale(gray, 1.3, 5)
                
                for (x, y, w, h) in faces:
                    if len(faces_data) < sample_count and i % 10 == 0:
                        crop_img = frame[y:y+h, x:x+w, :]
                        resized_img = cv2.resize(crop_img, (50, 50))
                        faces_data.append(resized_img.flatten())  # Flatten for KNN
                    
                    # Draw rectangle and count
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, f"Samples: {len(faces_data)}/{sample_count}", 
                               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Update progress
                progress = (len(faces_data) / sample_count) * 100
                self.capture_status['progress'] = progress
                
                cv2.imshow(f"Face Capture - {cadet_name}", frame)
                cv2.waitKey(1)
                i += 1
                frame_count += 1
                
                # Break if no face detected for too long
                if frame_count > 300:  # ~10 seconds at 30fps
                    self.capture_status['message'] = "No face detected for too long. Please position your face in the camera."
                    frame_count = 0  # Reset counter
            
            video.release()
            cv2.destroyAllWindows()
            
            if len(faces_data) >= 30:  # Minimum samples needed
                # Store in memory for later saving
                cadet_key = f"{cadet_id}_{cadet_name}"
                enhanced_face_recognition_v2.face_embedding_data[cadet_key] = {
                    'faces': np.array(faces_data),
                    'label': cadet_name,
                    'cadet_id': cadet_id
                }
                
                enhanced_face_recognition_v2.speak(f"Face capture completed for {cadet_name}. {len(faces_data)} samples collected.")
                self.capture_status['message'] = f"Successfully captured {len(faces_data)} face samples"
                self.capture_status['progress'] = 100
            else:
                self.capture_status['error'] = f"Insufficient face samples captured ({len(faces_data)}/{sample_count})"
                
        except Exception as e:
            self.capture_status['error'] = f"Error during face capture: {str(e)}"
        
        finally:
            self.capture_status['active'] = False
            self.is_capturing = False
    
    def start_training(self):
        """Start background training of KNN classifier"""
        if self.is_training:
            return False, "Training already in progress"
        
        if not enhanced_face_recognition_v2.face_embedding_data:
            return False, "No face data available for training"
        
        self.training_status = {
            'active': True,
            'progress': 0,
            'message': "Starting KNN training...",
            'error': None
        }
        
        self.training_thread = threading.Thread(
            target=self._train_knn_worker,
            daemon=True
        )
        self.training_thread.start()
        
        return True, "KNN training started"
    
    def stop_training(self):
        """Stop the current training process"""
        self.is_training = False
        self.training_status['active'] = False
        self.training_status['message'] = "Training stopped by user"
    
    def _train_knn_worker(self):
        """Worker function for background KNN training"""
        self.is_training = True
        
        try:
            self.training_status['progress'] = 10
            self.training_status['message'] = "Preparing face data..."
            
            # Prepare all face data
            all_faces = []
            all_labels = []
            
            self.training_status['progress'] = 30
            self.training_status['message'] = "Loading face samples..."
            
            # Collect all face data
            for cadet_key, data in enhanced_face_recognition_v2.face_embedding_data.items():
                faces = data['faces']
                label = data['label']
                for face in faces:
                    all_faces.append(face)
                    all_labels.append(label)
            
            self.training_status['progress'] = 50
            self.training_status['message'] = "Loading existing data..."
            
            # Add to existing data if any
            if os.path.exists(enhanced_face_recognition_v2.faces_data_file):
                with open(enhanced_face_recognition_v2.faces_data_file, 'rb') as f:
                    existing_faces = pickle.load(f)
                with open(enhanced_face_recognition_v2.labels_file, 'rb') as f:
                    existing_labels = pickle.load(f)
                
                all_faces = np.vstack([existing_faces, all_faces]) if len(existing_faces) > 0 else np.array(all_faces)
                all_labels = existing_labels + all_labels if len(existing_labels) > 0 else all_labels
            else:
                all_faces = np.array(all_faces)
            
            self.training_status['progress'] = 70
            self.training_status['message'] = f"Training KNN classifier with {len(all_faces)} samples..."
            
            # Train KNN classifier
            enhanced_face_recognition_v2.knn_classifier = KNeighborsClassifier(n_neighbors=5)
            enhanced_face_recognition_v2.knn_classifier.fit(all_faces, all_labels)
            
            self.training_status['progress'] = 90
            self.training_status['message'] = "Saving trained model..."
            
            # Save to files
            with open(enhanced_face_recognition_v2.faces_data_file, 'wb') as f:
                pickle.dump(all_faces, f)
            with open(enhanced_face_recognition_v2.labels_file, 'wb') as f:
                pickle.dump(all_labels, f)
            
            self.training_status['progress'] = 100
            self.training_status['message'] = f"Training completed successfully! {len(all_faces)} samples trained."
            
            enhanced_face_recognition_v2.speak("Face recognition training completed successfully!")
            
            # Clear the temporary data after successful training
            enhanced_face_recognition_v2.face_embedding_data.clear()
            
        except Exception as e:
            self.training_status['error'] = f"Error during training: {str(e)}"
            self.training_status['message'] = f"Training failed: {str(e)}"
        
        finally:
            self.training_status['active'] = False
            self.is_training = False
    
    def get_capture_status(self):
        """Get current face capture status"""
        return self.capture_status.copy()
    
    def get_training_status(self):
        """Get current training status"""
        return self.training_status.copy()
    
    def get_system_status(self):
        """Get overall system status"""
        return {
            'capture_active': self.is_capturing,
            'training_active': self.is_training,
            'knn_available': enhanced_face_recognition_v2.knn_classifier is not None,
            'face_data_count': len(enhanced_face_recognition_v2.face_embedding_data),
            'capture_status': self.get_capture_status(),
            'training_status': self.get_training_status()
        }


# Global instance
background_processor = BackgroundFaceProcessor()