"""
Enhanced Face Detection and Recognition System
Uses YOLO for robust face detection and KNN for accurate recognition
Includes fallback mechanisms for reliability
"""


import os
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO
import json
import pickle
from sklearn.neighbors import KNeighborsClassifier

class SimpleFaceRecognition:
    def __init__(self):
        self.known_faces = {}  # cadet_id -> {name, batch, image_path, features}
        self.face_cascade = None
        self.model = None  # YOLO model
        self.knn_classifier = None  # KNN classifier
        self.faces_data = []  # Face data for KNN
        self.labels = []  # Labels for KNN
        self.data_dir = 'data'
        self.faces_data_file = os.path.join(self.data_dir, 'faces_data.pkl')
        self.labels_file = os.path.join(self.labels_file, 'labels.pkl')
        self.confidence_threshold = 0.5

        # Create data directory if it doesn't exist
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

        self.load_face_cascade()
        self.load_yolo_model()
        self.initialize_knn()
        
    def load_face_cascade(self):
        """Load OpenCV face cascade"""
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            print("OpenCV face cascade loaded successfully")
        except Exception as e:
            print(f"Error loading face cascade: {e}")

    def load_yolo_model(self):
        """Load YOLO model for face detection (if available)"""
        try:
            from ultralytics import YOLO
            # Use pre-trained face detection model
            self.model = YOLO('yolov8n.pt')  # Lightweight model
            print("YOLO model loaded successfully!")
            return True
        except Exception as e:
            print(f"YOLO model not available: {e}")
            return False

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
                    return True
            return False
        except Exception as e:
            print(f"Error initializing KNN: {str(e)}")
            return False
    
    def extract_face_features(self, image_path):
        """Extract facial features from image using YOLO detection"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return None

            # Try YOLO detection first
            if self.model:
                results = self.model(image)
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
                                face_roi = image[y1:y2, x1:x2]
                                w, h = x2 - x1, y2 - y1

                                # Resize to standard size
                                face_roi = cv2.resize(face_roi, (100, 100))
                                gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

                                # Calculate enhanced features
                                features = {
                                    'histogram': cv2.calcHist([gray_face], [0], None, [256], [0, 256]).flatten().tolist(),
                                    'mean_intensity': float(np.mean(gray_face)),
                                    'std_intensity': float(np.std(gray_face)),
                                    'face_size': float(w * h),
                                    'face_ratio': float(w / h) if h > 0 else 1.0,
                                    'confidence': confidence,
                                    'detection_method': 'YOLO'
                                }
                                return features

            # Fall back to OpenCV cascade
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)

            if len(faces) == 0:
                return None

            # Use the largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face

            # Extract face region
            face_roi = gray[y:y+h, x:x+w]

            # Resize to standard size
            face_roi = cv2.resize(face_roi, (100, 100))

            # Calculate simple features
            features = {
                'histogram': cv2.calcHist([face_roi], [0], None, [256], [0, 256]).flatten().tolist(),
                'mean_intensity': float(np.mean(face_roi)),
                'std_intensity': float(np.std(face_roi)),
                'face_size': float(w * h),
                'face_ratio': float(w / h) if h > 0 else 1.0,
                'confidence': 0.8,  # Estimated confidence for OpenCV
                'detection_method': 'OpenCV'
            }

            return features

        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            return None
    
    def compare_faces(self, features1, features2):
        """Compare two face feature sets with improved scoring"""
        if not features1 or not features2:
            return 0.0

        try:
            # Compare histograms
            hist1 = np.array(features1['histogram'])
            hist2 = np.array(features2['histogram'])

            # Normalize histograms
            hist1 = hist1 / (np.sum(hist1) + 1e-7)
            hist2 = hist2 / (np.sum(hist2) + 1e-7)

            # Calculate correlation
            correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

            # Compare other features
            mean_diff = abs(features1['mean_intensity'] - features2['mean_intensity']) / 255.0
            std_diff = abs(features1['std_intensity'] - features2['std_intensity']) / 255.0
            size_diff = abs(features1['face_size'] - features2['face_size']) / max(features1['face_size'], features2['face_size'], 1)

            # Combine scores with improved weighting
            histogram_score = max(0, correlation)  # correlation is between -1 and 1
            feature_score = (3 - (mean_diff + std_diff + size_diff)) / 3.0  # between 0 and 1
            feature_score = max(0, feature_score)

            # Weighted combination - give more weight to histogram for better accuracy
            final_score = (histogram_score * 0.8 + feature_score * 0.2)

            # Apply confidence adjustment based on detection method
            confidence_factor = 1.0
            if features1.get('detection_method') == 'YOLO' and features2.get('detection_method') == 'YOLO':
                confidence_factor = 1.1  # Slight boost for YOLO-detected faces
            elif features1.get('detection_method') == 'OpenCV' or features2.get('detection_method') == 'OpenCV':
                confidence_factor = 0.9  # Slight penalty for OpenCV-detected faces

            final_score = min(1.0, final_score * confidence_factor)

            return final_score

        except Exception as e:
            print(f"Error comparing faces: {e}")
            return 0.0
    
    def load_cadets(self, cadet_data):
        """Load cadet data and extract features with KNN training"""
        self.known_faces = {}
        all_faces = []
        all_labels = []

        for cadet in cadet_data:
            try:
                if cadet.get('image_path') and os.path.exists(cadet['image_path']):
                    features = self.extract_face_features(cadet['image_path'])

                    if features:
                        self.known_faces[cadet['cadet_id']] = {
                            'name': cadet['name'],
                            'batch': cadet['batch'],
                            'image_path': cadet['image_path'],
                            'features': features
                        }
                        print(f"Loaded features for cadet {cadet['name']} ({cadet['cadet_id']})")

                        # Prepare data for KNN training
                        image = cv2.imread(cadet['image_path'])
                        if image is not None:
                            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                            face_roi = gray[features['y']:features['y']+features['h'], features['x']:features['x']+features['w']]
                            face_roi = cv2.resize(face_roi, (50, 50))
                            all_faces.append(face_roi.flatten())
                            all_labels.append(cadet['name'])

                    else:
                        print(f"Could not extract features from {cadet['image_path']}")

            except Exception as e:
                print(f"Error loading cadet {cadet.get('cadet_id', 'unknown')}: {e}")

        # Train KNN classifier if we have enough data
        if len(all_faces) >= 5 and len(all_labels) >= 5:
            try:
                self.knn_classifier = KNeighborsClassifier(n_neighbors=min(3, len(all_faces)))
                self.knn_classifier.fit(all_faces, all_labels)
                print(f"KNN classifier trained with {len(all_faces)} samples")
            except Exception as e:
                print(f"Error training KNN classifier: {e}")

        print(f"Loaded {len(self.known_faces)} cadet face features")
    
    def recognize_face(self, image_data):
        """Recognize face from image data with enhanced methods"""
        try:
            # Decode image
            if ',' in image_data:
                image_data = image_data.split(',')[1]

            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            # Try KNN recognition first if available
            if self.knn_classifier is not None:
                knn_result, knn_message = self.recognize_face_knn(image_cv)
                if knn_result and knn_result['confidence'] > 0.6:  # Higher threshold for KNN
                    return {
                        'cadet_id': knn_result.get('cadet_id', 'unknown'),
                        'name': knn_result['name'],
                        'batch': knn_result.get('batch', 'unknown'),
                        'confidence': knn_result['confidence'],
                        'method': 'knn_recognition'
                    }, f"Face recognized via KNN: {knn_result['name']} (confidence: {knn_result['confidence']:.2f})"

            # Fall back to feature-based recognition
            input_features = self.extract_features_from_image(image_cv)

            if not input_features:
                return None, "Could not detect face in image"

            if not self.known_faces:
                return None, "No known faces loaded"

            # Compare with all known faces
            best_match = None
            best_score = 0.0
            best_cadet = None

            for cadet_id, cadet_info in self.known_faces.items():
                score = self.compare_faces(input_features, cadet_info['features'])

                if score > best_score:
                    best_score = score
                    best_cadet = cadet_info
                    best_match = cadet_id

            # Set threshold for recognition
            threshold = 0.4  # Higher threshold for better accuracy

            if best_score > threshold and best_cadet:
                return {
                    'cadet_id': best_match,
                    'name': best_cadet['name'],
                    'batch': best_cadet['batch'],
                    'confidence': best_score,
                    'method': 'enhanced_features'
                }, f"Face recognized: {best_cadet['name']} (confidence: {best_score:.2f})"
            else:
                return None, f"No matching face found (best score: {best_score:.2f})"

        except Exception as e:
            return None, f"Error in face recognition: {str(e)}"

    def recognize_face_knn(self, image):
        """Recognize face using KNN classifier"""
        if self.knn_classifier is None:
            return None, "KNN classifier not available"

        if self.face_cascade is None:
            return None, "Face cascade not available"

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Try YOLO detection first
            if self.model:
                results = self.model(image)
                if results and len(results) > 0:
                    result = results[0]
                    if hasattr(result, 'boxes') and result.boxes is not None:
                        boxes = result.boxes
                        for i in range(len(boxes)):
                            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                            confidence = float(boxes.conf[i])
                            class_id = int(boxes.cls[i])

                            if class_id == 0 and confidence >= self.confidence_threshold:
                                crop_img = image[y1:y2, x1:x2, :]
                                resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)

                                # Predict using KNN
                                prediction = self.knn_classifier.predict(resized_img)
                                probabilities = self.knn_classifier.predict_proba(resized_img)
                                confidence = np.max(probabilities)

                                predicted_name = prediction[0]

                                # Find cadet info
                                for cadet_id, cadet_info in self.known_faces.items():
                                    if cadet_info['name'] == predicted_name:
                                        return {
                                            'name': predicted_name,
                                            'cadet_id': cadet_id,
                                            'batch': cadet_info['batch'],
                                            'confidence': confidence,
                                            'bbox': (x1, y1, x2 - x1, y2 - y1)
                                        }, f"Face recognized: {predicted_name} (confidence: {confidence:.2f})"

            # Fall back to OpenCV cascade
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

            # Find cadet info
            for cadet_id, cadet_info in self.known_faces.items():
                if cadet_info['name'] == predicted_name:
                    return {
                        'name': predicted_name,
                        'cadet_id': cadet_id,
                        'batch': cadet_info['batch'],
                        'confidence': confidence,
                        'bbox': (x, y, w, h)
                    }, f"Face recognized: {predicted_name} (confidence: {confidence:.2f})"

            return None, "Recognized face but no matching cadet found"

        except Exception as e:
            return None, f"Error in KNN face recognition: {str(e)}"
    
    def extract_features_from_image(self, image):
        """Extract features from image array using YOLO detection"""
        try:
            # Try YOLO detection first
            if self.model:
                results = self.model(image)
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
                                face_roi = image[y1:y2, x1:x2]
                                w, h = x2 - x1, y2 - y1

                                # Convert to grayscale and resize
                                gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                                resized_face = cv2.resize(gray_face, (100, 100))

                                # Calculate enhanced features
                                features = {
                                    'histogram': cv2.calcHist([resized_face], [0], None, [256], [0, 256]).flatten().tolist(),
                                    'mean_intensity': float(np.mean(resized_face)),
                                    'std_intensity': float(np.std(resized_face)),
                                    'face_size': float(w * h),
                                    'face_ratio': float(w / h) if h > 0 else 1.0,
                                    'confidence': confidence,
                                    'detection_method': 'YOLO',
                                    'x': x1,
                                    'y': y1,
                                    'w': w,
                                    'h': h
                                }
                                return features

            # Fall back to OpenCV cascade
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                return None

            # Use largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face

            # Extract face region
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))

            # Calculate features
            features = {
                'histogram': cv2.calcHist([face_roi], [0], None, [256], [0, 256]).flatten().tolist(),
                'mean_intensity': float(np.mean(face_roi)),
                'std_intensity': float(np.std(face_roi)),
                'face_size': float(w * h),
                'face_ratio': float(w / h) if h > 0 else 1.0,
                'confidence': 0.8,  # Estimated confidence for OpenCV
                'detection_method': 'OpenCV',
                'x': x,
                'y': y,
                'w': w,
                'h': h
            }

            return features

        except Exception as e:
            print(f"Error extracting features: {e}")
            return None

# Global instance
simple_face_recognition = SimpleFaceRecognition()