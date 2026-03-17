import os
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timedelta
import pandas as pd
import json
import base64
from io import BytesIO
from PIL import Image
from face_recognition_enhanced import enhanced_face_recognition

# Try to import improved face recognition (robust like Kent's)
try:
    from improved_face_recognition import improved_face_recognition
    IMPROVED_RECOGNITION_AVAILABLE = True
    print("Improved face recognition available")
except ImportError as e:
    print(f"Improved face recognition not available: {e}")
    IMPROVED_RECOGNITION_AVAILABLE = False
    improved_face_recognition = None

# Try to import enhanced features, fall back gracefully if not available
try:
    from enhanced_face_recognition_v2 import enhanced_face_recognition_v2
    ENHANCED_FEATURES_AVAILABLE = True
except ImportError as e:
    print(f"Enhanced face recognition features not available: {e}")
    print("Using basic face recognition system only.")
    ENHANCED_FEATURES_AVAILABLE = False
    enhanced_face_recognition_v2 = None

try:
    from background_face_processor import background_processor
    BACKGROUND_PROCESSOR_AVAILABLE = True
except ImportError as e:
    print(f"Background processor not available: {e}")
    BACKGROUND_PROCESSOR_AVAILABLE = False
    background_processor = None

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    role = db.Column(db.String(20), nullable=False)  # staff or admin
    institute = db.Column(db.String(100), nullable=False)

class Cadet(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    cadet_id = db.Column(db.String(20), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    batch = db.Column(db.String(50), nullable=False)
    institute = db.Column(db.String(100), nullable=False)
    image_path = db.Column(db.String(200), nullable=False)
    face_embedding = db.Column(db.Text, nullable=True)
    is_deleted = db.Column(db.Boolean, default=False, nullable=False)
    deleted_at = db.Column(db.DateTime, nullable=True)
    deleted_by = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    cadet_id = db.Column(db.String(20), nullable=False)
    date = db.Column(db.Date, nullable=False)
    time = db.Column(db.Time, nullable=False)
    batch = db.Column(db.String(50), nullable=False)
    institute = db.Column(db.String(100), nullable=False)
    is_discarded = db.Column(db.Boolean, default=False, nullable=False)
    discarded_at = db.Column(db.DateTime, nullable=True)
    discarded_by = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    discard_reason = db.Column(db.Text, nullable=True)

# Create directories if they don't exist
if not os.path.exists('static'):
    os.makedirs('static')
if not os.path.exists('static/cadet_images'):
    os.makedirs('static/cadet_images')

# Routes
@app.route('/')
def index():
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']
    
    user = User.query.filter_by(username=username, password=password).first()
    
    if user:
        session['user_id'] = user.id
        session['username'] = user.username
        session['role'] = user.role
        session['institute'] = user.institute
        
        if user.role == 'staff':
            return redirect(url_for('staff_dashboard'))
        elif user.role == 'admin':
            return redirect(url_for('admin_dashboard'))
    
    return redirect(url_for('index'))
@app.route('/api/login', methods=['POST'])
def api_login():
    username = request.json.get('username')
    password = request.json.get('password')
    
    user = User.query.filter_by(username=username, password=password).first()
    
    if user:
        session['user_id'] = user.id
        session['username'] = user.username
        session['role'] = user.role
        session['institute'] = user.institute
        
        return jsonify({'success': True, 'role': user.role, 'institute': user.institute})
    
    return jsonify({'success': False, 'message': 'Invalid credentials'})


@app.route('/staff/dashboard')
def staff_dashboard():
    if 'user_id' not in session or session['role'] != 'staff':
        return redirect(url_for('index'))
    return render_template('staff_dashboard.html')

@app.route('/admin/dashboard')
def admin_dashboard():
    if 'user_id' not in session or session['role'] != 'admin':
        return redirect(url_for('index'))
    return render_template('admin_dashboard.html')

@app.route('/api/detect_faces', methods=['POST'])
def detect_faces():
    """New endpoint for real-time face detection without marking attendance"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    image_data = request.json.get('image')
    if not image_data:
        return jsonify({'success': False, 'message': 'Image data is required'})

    # Process image with enhanced face recognition
    face_result = enhanced_face_recognition.process_image_for_attendance(image_data, session['institute'])
    
    return jsonify(face_result)

@app.route('/api/add_cadet', methods=['POST'])
def add_cadet():
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    cadet_id = request.json['cadet_id']
    name = request.json['name']
    batch = request.json['batch']
    institute = session['institute']
    image_data = request.json['image']

    # First, validate the image has detectable faces
    face_result = enhanced_face_recognition.process_image_for_attendance(image_data, institute)
    
    if not face_result['success']:
        return jsonify({
            'success': False, 
            'message': f'Cannot add cadet: {face_result["message"]}'
        })

    if face_result['faces_detected'] == 0:
        return jsonify({
            'success': False, 
            'message': 'No faces detected in the image. Please provide a clear photo with visible face.'
        })

    if face_result['faces_detected'] > 1:
        return jsonify({
            'success': False, 
            'message': 'Multiple faces detected. Please provide a photo with only one person.'
        })

    # Decode base64 image
    image_data = image_data.split(',')[1] if ',' in image_data else image_data
    image_bytes = base64.b64decode(image_data)
    image = Image.open(BytesIO(image_bytes))

    image_filename = f"{cadet_id}.jpg"
    image_path = os.path.join('static/cadet_images', image_filename)
    image.save(image_path)

    # Extract face embedding using enhanced system
    try:
        embedding_result = enhanced_face_recognition.get_face_embedding(image_data)
        if embedding_result['success']:
            face_embedding_json = json.dumps({
                'embedding': embedding_result['embedding'],
                'method': embedding_result['method'],
                'confidence': embedding_result.get('confidence', 0),
                'bbox': embedding_result.get('bbox'),
                'detection_method': 'YOLO' if enhanced_face_recognition.model else 'OpenCV'
            })
            
            print(f"Successfully extracted embedding for cadet {cadet_id} with confidence {embedding_result.get('confidence', 0)}")
        else:
            face_embedding_json = json.dumps({
                'embedding': None,
                'method': 'failed',
                'error': embedding_result.get('message')
            })
            print(f"Failed to extract embedding for cadet {cadet_id}: {embedding_result.get('message')}")
    except Exception as e:
        print(f"Error extracting face embedding for cadet {cadet_id}: {e}")
        face_embedding_json = json.dumps({
            'embedding': None,
            'method': 'error',
            'error': str(e)
        })

    # Create cadet record
    cadet = Cadet(
        cadet_id=cadet_id,
        name=name,
        batch=batch,
        institute=institute,
        image_path=image_path,
        face_embedding=face_embedding_json
    )
    
    try:
        # Check if cadet_id already exists
        existing_cadet = Cadet.query.filter_by(cadet_id=cadet_id).first()
        
        if existing_cadet:
            if existing_cadet.is_deleted:
                return jsonify({
                    'success': False, 
                    'message': f'Cadet ID {cadet_id} already exists but was previously deleted. Please restore the cadet instead.',
                    'error_type': 'deleted_cadet_exists',
                    'cadet_info': {
                        'cadet_id': existing_cadet.cadet_id,
                        'name': existing_cadet.name,
                        'deleted_at': existing_cadet.deleted_at.strftime('%Y-%m-%d %H:%M:%S') if existing_cadet.deleted_at else None
                    }
                })
            else:
                return jsonify({
                    'success': False, 
                    'message': f'Cadet ID {cadet_id} already exists. Please use a different ID.',
                    'error_type': 'cadet_exists'
                })

        db.session.add(cadet)
        db.session.commit()
        
        return jsonify({
            'success': True, 
            'message': f'Cadet {name} added successfully with face confidence {face_result.get("confidence", "N/A")}',
            'face_detection': {
                'faces_detected': face_result['faces_detected'],
                'confidence': face_result.get('confidence'),
                'method': 'YOLO' if enhanced_face_recognition.model else 'OpenCV'
            }
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error saving cadet: {str(e)}'})

@app.route('/api/add_cadet_advanced', methods=['POST'])
def add_cadet_advanced():
    """Enhanced cadet addition with KNN-based face recognition"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    if not BACKGROUND_PROCESSOR_AVAILABLE:
        return jsonify({
            'success': False, 
            'message': 'Enhanced face recognition features not available. Please install required dependencies: pip install scikit-learn pywin32'
        })

    cadet_id = request.json['cadet_id']
    name = request.json['name']
    batch = request.json['batch']
    sample_count = request.json.get('sample_count', 100)
    
    try:
        # Start background face capture
        success, message = background_processor.start_face_capture(name, cadet_id, sample_count)
        
        if not success:
            return jsonify({'success': False, 'message': message})
        
        return jsonify({
            'success': True,
            'message': message,
            'status': background_processor.get_capture_status()
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error starting face capture: {str(e)}'})

@app.route('/api/start_training', methods=['POST'])
def start_training():
    """Start KNN training with collected face data"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    if not BACKGROUND_PROCESSOR_AVAILABLE:
        return jsonify({
            'success': False, 
            'message': 'Enhanced face recognition features not available. Please install required dependencies.'
        })

    try:
        success, message = background_processor.start_training()
        
        return jsonify({
            'success': success,
            'message': message,
            'status': background_processor.get_training_status()
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error starting training: {str(e)}'})

@app.route('/api/get_system_status', methods=['GET'])
def get_system_status():
    """Get the status of face recognition system"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Unauthorized'})

    if not BACKGROUND_PROCESSOR_AVAILABLE:
        return jsonify({
            'success': True,
            'status': {
                'enhanced_features_available': False,
                'message': 'Enhanced features not available. Install scikit-learn and pywin32 for full functionality.'
            }
        })

    try:
        status = background_processor.get_system_status()
        status['enhanced_features_available'] = True
        return jsonify({'success': True, 'status': status})
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error getting system status: {str(e)}'})

@app.route('/api/stop_processing', methods=['POST'])
def stop_processing():
    """Stop any ongoing face processing"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    if not BACKGROUND_PROCESSOR_AVAILABLE:
        return jsonify({
            'success': False, 
            'message': 'Enhanced face recognition features not available.'
        })

    try:
        background_processor.stop_face_capture()
        background_processor.stop_training()
        
        return jsonify({
            'success': True,
            'message': 'Processing stopped successfully'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error stopping processing: {str(e)}'})

@app.route('/api/process_attendance_v2', methods=['POST'])
def process_attendance_v2():
    """Enhanced attendance processing with KNN recognition"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    if not ENHANCED_FEATURES_AVAILABLE:
        return jsonify({
            'success': False, 
            'message': 'Enhanced face recognition features not available. Please install scikit-learn for full functionality.'
        })

    # Get image data from request
    image_data = request.json.get('image')

    if not image_data:
        return jsonify({'success': False, 'message': 'Image data is required'})

    # Process image with enhanced face recognition
    face_result = enhanced_face_recognition_v2.process_image_for_attendance(image_data, session['institute'])
    
    if not face_result['success']:
        return jsonify({
            'success': False, 
            'message': face_result['message'],
            'faces_detected': face_result.get('faces_detected', 0)
        })

    # Use enhanced KNN recognition if available
    recognized_cadet = None
    recognition_message = "Face detected but no KNN model available"
    
    if face_result.get('recognition'):
        recognition_result = face_result['recognition']
        if recognition_result and recognition_result.get('confidence', 0) > 0.6:
            # Find cadet in database by name
            from app import Cadet
            cadet = Cadet.query.filter_by(name=recognition_result['name'], institute=session['institute'], is_deleted=False).first()
            if cadet:
                recognized_cadet = cadet
                recognition_message = f"Face recognized: {recognition_result['name']} (confidence: {recognition_result['confidence']:.2f})"
    
    if not recognized_cadet:
        # Fall back to original recognition method
        recognized_cadet, recognition_message = enhanced_face_recognition.recognize_face_from_db(
            image_data, session['institute']
        )
    
    if not recognized_cadet:
        return jsonify({
            'success': False, 
            'message': f"{face_result['message']} - {recognition_message}",
            'faces_detected': face_result['faces_detected'],
            'confidence': face_result.get('confidence'),
            'recognition_error': recognition_message
        })

    cadet = recognized_cadet

    # Enhanced duplicate checking with 24-hour window
    is_duplicate, duplicate_message = enhanced_face_recognition.check_duplicate_attendance(
        cadet.cadet_id, session['institute'], hours_threshold=24
    )

    if is_duplicate:
        return jsonify({
            'success': True,
            'message': f'Attendance already marked for Cadet {cadet.cadet_id} - {cadet.name} ({duplicate_message})',
            'cadet_id': cadet.cadet_id,
            'cadet_name': cadet.name,
            'duplicate': True
        })

    # Mark attendance
    today = datetime.now().date()
    now = datetime.now().time()

    attendance = Attendance(
        cadet_id=cadet.cadet_id,
        date=today,
        time=now,
        batch=cadet.batch,
        institute=session['institute']
    )
    db.session.add(attendance)
    db.session.commit()

    # Add voice output for successful attendance (if available)
    if ENHANCED_FEATURES_AVAILABLE:
        try:
            enhanced_face_recognition_v2.speak(f"Attendance marked for {cadet.name}")
        except:
            pass  # Voice not available

    return jsonify({
        'success': True,
        'message': f'Attendance marked successfully for Cadet {cadet.cadet_id} - {cadet.name} with confidence {face_result.get("confidence", "N/A")}',
        'cadet_id': cadet.cadet_id,
        'cadet_name': cadet.name,
        'confidence': face_result.get('confidence'),
        'faces_detected': face_result['faces_detected'],
        'recognition_method': 'KNN' if face_result.get('recognition') else 'Legacy',
        'duplicate': False
    })

@app.route('/api/view_cadet_list')
def api_view_cadet_list():
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    cadets = Cadet.query.filter_by(institute=session['institute'], is_deleted=False).all()
    cadet_list = [{
        'id': c.id, 
        'cadet_id': c.cadet_id, 
        'name': c.name, 
        'batch': c.batch, 
        'image_path': c.image_path,
        'is_deleted': c.is_deleted
    } for c in cadets]
    return jsonify({'success': True, 'cadets': cadet_list})

@app.route('/api/delete_cadet', methods=['POST'])
def delete_cadet():
    """Safely delete a cadet without disturbing attendance flow"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    cadet_id = request.json.get('cadet_id')
    if not cadet_id:
        return jsonify({'success': False, 'message': 'Cadet ID is required'})

    # Find the cadet in the same institute
    cadet = Cadet.query.filter_by(
        cadet_id=cadet_id, 
        institute=session['institute'], 
        is_deleted=False
    ).first()

    if not cadet:
        return jsonify({'success': False, 'message': 'Cadet not found or already deleted'})

    # Check if cadet has attendance records (excluding discarded)
    attendance_count = Attendance.query.filter_by(cadet_id=cadet_id, is_discarded=False).count()
    
    try:
        # Soft delete - mark as deleted but preserve attendance history
        cadet.is_deleted = True
        cadet.deleted_at = datetime.now()
        cadet.deleted_by = session['user_id']
        
        db.session.commit()
        
        # Get attendance statistics
        attendance_stats = get_cadet_attendance_stats(cadet_id)
        
        return jsonify({
            'success': True,
            'message': f'Cadet {cadet.name} (ID: {cadet_id}) has been safely deleted. Attendance history preserved.',
            'cadet_info': {
                'id': cadet.id,
                'cadet_id': cadet.cadet_id,
                'name': cadet.name,
                'batch': cadet.batch
            },
            'attendance_preserved': True,
            'attendance_records': attendance_count,
            'attendance_stats': attendance_stats
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error deleting cadet: {str(e)}'})

@app.route('/api/restore_cadet', methods=['POST'])
def restore_cadet():
    """Restore a deleted cadet"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    cadet_id = request.json.get('cadet_id')
    if not cadet_id:
        return jsonify({'success': False, 'message': 'Cadet ID is required'})

    # Find the deleted cadet in the same institute
    cadet = Cadet.query.filter_by(
        cadet_id=cadet_id, 
        institute=session['institute'], 
        is_deleted=True
    ).first()

    if not cadet:
        return jsonify({'success': False, 'message': 'Deleted cadet not found'})

    try:
        # Restore the cadet
        cadet.is_deleted = False
        cadet.deleted_at = None
        cadet.deleted_by = None
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'Cadet {cadet.name} (ID: {cadet_id}) has been restored successfully.',
            'cadet_info': {
                'id': cadet.id,
                'cadet_id': cadet.cadet_id,
                'name': cadet.name,
                'batch': cadet.batch
            }
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error restoring cadet: {str(e)}'})

@app.route('/api/view_deleted_cadets')
def view_deleted_cadets():
    """View deleted cadets (for admin recovery)"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    deleted_cadets = Cadet.query.filter_by(
        institute=session['institute'], 
        is_deleted=True
    ).all()
    
    cadet_list = [{
        'id': c.id,
        'cadet_id': c.cadet_id,
        'name': c.name,
        'batch': c.batch,
        'deleted_at': c.deleted_at.strftime('%Y-%m-%d %H:%M:%S') if c.deleted_at else None,
        'attendance_count': Attendance.query.filter_by(cadet_id=c.cadet_id, is_discarded=False).count()
    } for c in deleted_cadets]
    
    return jsonify({'success': True, 'deleted_cadets': cadet_list})

def get_cadet_attendance_stats(cadet_id):
    """Get attendance statistics for a cadet"""
    try:
        total_attendance = Attendance.query.filter_by(cadet_id=cadet_id, is_discarded=False).count()
        
        # Get attendance by date range (last 30 days)
        from datetime import timedelta
        thirty_days_ago = datetime.now() - timedelta(days=30)
        recent_attendance = Attendance.query.filter(
            Attendance.cadet_id == cadet_id,
            Attendance.date >= thirty_days_ago.date(),
            Attendance.is_discarded == False
        ).count()
        
        # Get last attendance date
        last_attendance = Attendance.query.filter_by(cadet_id=cadet_id, is_discarded=False).order_by(
            Attendance.date.desc(), Attendance.time.desc()
        ).first()
        
        last_attendance_date = last_attendance.date.strftime('%Y-%m-%d') if last_attendance else None
        
        return {
            'total_attendance': total_attendance,
            'recent_attendance_30_days': recent_attendance,
            'last_attendance_date': last_attendance_date
        }
    except Exception as e:
        return {'error': str(e)}

@app.route('/staff/add_cadet')
def add_cadet_page():
    if 'user_id' not in session or session['role'] != 'staff':
        return redirect(url_for('index'))
    return render_template('add_cadet.html')

@app.route('/staff/add_cadet', methods=['POST'])
def add_cadet_form():
    if 'user_id' not in session or session['role'] != 'staff':
        return redirect(url_for('index'))

    cadet_id = request.form['cadet_id']
    name = request.form['name']
    batch = request.form['batch']
    institute = session['institute']
    image_file = request.files['image']

    if image_file:
        # Check if cadet_id already exists (including soft-deleted ones)
        existing_cadet = Cadet.query.filter_by(cadet_id=cadet_id).first()
        
        if existing_cadet:
            if existing_cadet.is_deleted:
                # If cadet exists but is deleted, ask to restore instead
                flash(f'Cadet ID {cadet_id} already exists but was previously deleted. Please use the restore function instead.', 'error')
                return redirect(url_for('view_cadet_list'))
            else:
                # Cadet exists and is active
                flash(f'Cadet ID {cadet_id} already exists. Please use a different ID.', 'error')
                return redirect(url_for('add_cadet_page'))

        try:
            # Save image
            image_filename = f"{cadet_id}.jpg"
            image_path = os.path.join('static/cadet_images', image_filename)
            image = Image.open(image_file)
            image.save(image_path)

            # For demo, skip embedding extraction since DeepFace has TensorFlow issues
            face_embedding_json = None

            # Create cadet record
            cadet = Cadet(
                cadet_id=cadet_id,
                name=name,
                batch=batch,
                institute=institute,
                image_path=image_path,
                face_embedding=face_embedding_json,
                is_deleted=False  # Ensure new cadets are not deleted
            )
            db.session.add(cadet)
            db.session.commit()
            
            flash(f'Cadet {name} (ID: {cadet_id}) added successfully!', 'success')

        except Exception as e:
            db.session.rollback()
            flash(f'Error adding cadet: {str(e)}', 'error')

    return redirect(url_for('view_cadet_list'))

@app.route('/staff/view_cadet_list')
def view_cadet_list():
    if 'user_id' not in session or session['role'] != 'staff':
        return redirect(url_for('index'))

    cadets = Cadet.query.filter_by(institute=session['institute']).all()
    return render_template('view_cadet_list.html', cadets=cadets)

@app.route('/staff/take_attendance')
def take_attendance():
    if 'user_id' not in session or session['role'] != 'staff':
        return redirect(url_for('index'))
    return render_template('take_attendance.html')

@app.route('/api/process_attendance', methods=['POST'])
def process_attendance():
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    # Get image data from request
    image_data = request.json.get('image')

    if not image_data:
        return jsonify({'success': False, 'message': 'Image data is required'})

    try:
        # Get cadets for this institute
        cadets = Cadet.query.filter_by(institute=session['institute'], is_deleted=False).all()
        cadet_data = [{
            'name': c.name,
            'cadet_id': c.cadet_id,
            'batch': c.batch,
            'image_path': c.image_path
        } for c in cadets]

        # Try improved face recognition first
        if IMPROVED_RECOGNITION_AVAILABLE:
            result = improved_face_recognition.process_image_for_attendance(image_data, cadet_data)
            
            if result['success'] and result.get('cadet_info'):
                cadet_info = result['cadet_info']
                
                # Find the cadet in database
                cadet = Cadet.query.filter_by(
                    cadet_id=cadet_info['cadet_id'], 
                    institute=session['institute'], 
                    is_deleted=False
                ).first()
                
                if cadet:
                    # Check for duplicate attendance
                    is_duplicate, duplicate_message = check_duplicate_attendance_simple(
                        cadet.cadet_id, session['institute']
                    )

                    if is_duplicate:
                        return jsonify({
                            'success': True,
                            'message': f'Attendance already marked for Cadet {cadet.cadet_id} - {cadet.name} ({duplicate_message})',
                            'cadet_id': cadet.cadet_id,
                            'cadet_name': cadet.name,
                            'duplicate': True
                        })

                    # Mark attendance
                    today = datetime.now().date()
                    now = datetime.now().time()

                    attendance = Attendance(
                        cadet_id=cadet.cadet_id,
                        date=today,
                        time=now,
                        batch=cadet.batch,
                        institute=session['institute']
                    )
                    db.session.add(attendance)
                    db.session.commit()

                    return jsonify({
                        'success': True,
                        'message': f'Attendance marked successfully for Cadet {cadet.cadet_id} - {cadet.name}',
                        'cadet_id': cadet.cadet_id,
                        'cadet_name': cadet.name,
                        'recognition_method': result.get('recognition_method', 'improved'),
                        'duplicate': False,
                        'processed_image': result.get('processed_image')
                    })
                else:
                    return jsonify({
                        'success': False,
                        'message': f'Cadet {cadet_info["name"]} not found in database'
                    })
            else:
                return jsonify({
                    'success': False,
                    'message': result['message'],
                    'faces_detected': result.get('faces_detected', 0)
                })
        else:
            # Fall back to original system
            face_result = enhanced_face_recognition.process_image_for_attendance(image_data, session['institute'])
            
            if not face_result['success']:
                return jsonify({
                    'success': False, 
                    'message': face_result['message'],
                    'faces_detected': face_result.get('faces_detected', 0)
                })

            # Use enhanced face recognition to find matching cadet
            recognized_cadet, recognition_message = enhanced_face_recognition.recognize_face_from_db(
                image_data, session['institute']
            )
            
            if not recognized_cadet:
                return jsonify({
                    'success': False, 
                    'message': f"{face_result['message']} - {recognition_message}",
                    'faces_detected': face_result['faces_detected'],
                    'confidence': face_result.get('confidence'),
                    'recognition_error': recognition_message
                })

            cadet = recognized_cadet

            # Enhanced duplicate checking with 24-hour window
            is_duplicate, duplicate_message = enhanced_face_recognition.check_duplicate_attendance(
                cadet.cadet_id, session['institute'], hours_threshold=24
            )

            if is_duplicate:
                return jsonify({
                    'success': True,
                    'message': f'Attendance already marked for Cadet {cadet.cadet_id} - {cadet.name} ({duplicate_message})',
                    'cadet_id': cadet.cadet_id,
                    'cadet_name': cadet.name,
                    'duplicate': True
                })

            # Mark attendance
            today = datetime.now().date()
            now = datetime.now().time()

            attendance = Attendance(
                cadet_id=cadet.cadet_id,
                date=today,
                time=now,
                batch=cadet.batch,
                institute=session['institute']
            )
            db.session.add(attendance)
            db.session.commit()

            return jsonify({
                'success': True,
                'message': f'Attendance marked successfully for Cadet {cadet.cadet_id} - {cadet.name} with confidence {face_result.get("confidence", "N/A")}',
                'cadet_id': cadet.cadet_id,
                'cadet_name': cadet.name,
                'confidence': face_result.get('confidence'),
                'faces_detected': face_result['faces_detected'],
                'recognition_method': 'Legacy',
                'duplicate': False
            })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error processing attendance: {str(e)}'})

def check_duplicate_attendance_simple(cadet_id, institute, hours_threshold=24):
    """Simple duplicate check without circular import"""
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

def recognize_cadet_by_face_data(image_data, institute):
    """
    Enhanced cadet recognition using face data
    In a production system, this would use proper face embeddings and similarity matching
    For demo, returns first cadet in the institute
    """
    cadets = Cadet.query.filter_by(institute=institute).all()
    if cadets:
        # In a real implementation, you would:
        # 1. Extract face embedding from the new image
        # 2. Compare with stored embeddings in the database
        # 3. Return the best match above confidence threshold
        
        # For demo purposes, return first cadet
        return cadets[0]
    return None

def recognize_face(image_data, institute):
    """Legacy function for backward compatibility"""
    return recognize_cadet_by_face_data(image_data, institute)

@app.route('/admin/reports')
def admin_reports():
    if 'user_id' not in session or session['role'] != 'admin':
        return redirect(url_for('index'))
    
    # Get all institutes for filtering
    institutes = db.session.query(User.institute).filter(User.role == 'staff').distinct().all()
    institutes = [inst[0] for inst in institutes]
    
    return render_template('admin_reports.html', institutes=institutes)

@app.route('/api/get_report')
def get_report():
    if 'user_id' not in session or session['role'] != 'admin':
        return jsonify({'success': False, 'message': 'Unauthorized'})
    
    institute = request.args.get('institute')
    batch = request.args.get('batch')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    # Build query (exclude discarded attendance records)
    query = db.session.query(Attendance).filter(Attendance.is_discarded == False)
    
    if institute:
        query = query.filter(Attendance.institute == institute)
    
    if batch:
        query = query.filter(Attendance.batch == batch)
    
    if start_date and end_date:
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()
        query = query.filter(Attendance.date.between(start, end))
    
    attendances = query.all()
    
    # Convert to list of dictionaries
    report_data = []
    for attendance in attendances:
        cadet = Cadet.query.filter_by(cadet_id=attendance.cadet_id).first()
        cadet_name = cadet.name if cadet else "Unknown"

        report_data.append({
            'cadet_id': attendance.cadet_id,
            'cadet_name': cadet_name,
            'date': attendance.date.strftime('%Y-%m-%d'),
            'time': attendance.time.strftime('%H:%M:%S'),
            'batch': attendance.batch,
            'institute': attendance.institute
        })

    return jsonify({'success': True, 'data': report_data})

@app.route('/api/discard_attendance', methods=['POST'])
def discard_attendance():
    """Discard an attendance record (soft delete)"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    attendance_id = request.json.get('attendance_id')
    reason = request.json.get('reason', 'No reason provided')

    if not attendance_id:
        return jsonify({'success': False, 'message': 'Attendance ID is required'})

    # Find the attendance record
    attendance = Attendance.query.get(attendance_id)
    
    if not attendance:
        return jsonify({'success': False, 'message': 'Attendance record not found'})

    # Check if already discarded
    if attendance.is_discarded:
        return jsonify({'success': False, 'message': 'Attendance record already discarded'})

    try:
        # Soft discard - mark as discarded but keep for audit
        attendance.is_discarded = True
        attendance.discarded_at = datetime.now()
        attendance.discarded_by = session['user_id']
        attendance.discard_reason = reason
        
        db.session.commit()
        
        # Get cadet info for response
        cadet = Cadet.query.filter_by(cadet_id=attendance.cadet_id).first()
        cadet_name = cadet.name if cadet else "Unknown"
        
        return jsonify({
            'success': True,
            'message': f'Attendance record for {cadet_name} (ID: {attendance.cadet_id}) on {attendance.date} has been discarded.',
            'attendance_info': {
                'id': attendance.id,
                'cadet_id': attendance.cadet_id,
                'cadet_name': cadet_name,
                'date': attendance.date.strftime('%Y-%m-%d'),
                'time': attendance.time.strftime('%H:%M:%S'),
                'discarded_at': attendance.discarded_at.strftime('%Y-%m-%d %H:%M:%S'),
                'reason': reason
            }
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error discarding attendance: {str(e)}'})

@app.route('/api/restore_attendance', methods=['POST'])
def restore_attendance():
    """Restore a discarded attendance record"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    attendance_id = request.json.get('attendance_id')

    if not attendance_id:
        return jsonify({'success': False, 'message': 'Attendance ID is required'})

    # Find the attendance record
    attendance = Attendance.query.get(attendance_id)
    
    if not attendance:
        return jsonify({'success': False, 'message': 'Attendance record not found'})

    # Check if it's discarded
    if not attendance.is_discarded:
        return jsonify({'success': False, 'message': 'Attendance record is not discarded'})

    try:
        # Restore the attendance record
        attendance.is_discarded = False
        attendance.discarded_at = None
        attendance.discarded_by = None
        attendance.discard_reason = None
        
        db.session.commit()
        
        # Get cadet info for response
        cadet = Cadet.query.filter_by(cadet_id=attendance.cadet_id).first()
        cadet_name = cadet.name if cadet else "Unknown"
        
        return jsonify({
            'success': True,
            'message': f'Attendance record for {cadet_name} (ID: {attendance.cadet_id}) on {attendance.date} has been restored.',
            'attendance_info': {
                'id': attendance.id,
                'cadet_id': attendance.cadet_id,
                'cadet_name': cadet_name,
                'date': attendance.date.strftime('%Y-%m-%d'),
                'time': attendance.time.strftime('%H:%M:%S')
            }
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': f'Error restoring attendance: {str(e)}'})

@app.route('/api/view_discarded_attendance')
def view_discarded_attendance():
    """View discarded attendance records"""
    if 'user_id' not in session or session['role'] != 'staff':
        return jsonify({'success': False, 'message': 'Unauthorized'})

    institute = request.args.get('institute', session['institute'])
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    # Build query for discarded attendance
    query = Attendance.query.filter_by(is_discarded=True, institute=institute)
    
    if start_date and end_date:
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()
        query = query.filter(Attendance.date.between(start, end))
    
    discarded_attendance = query.order_by(Attendance.date.desc(), Attendance.time.desc()).all()
    
    attendance_list = []
    for attendance in discarded_attendance:
        cadet = Cadet.query.filter_by(cadet_id=attendance.cadet_id).first()
        cadet_name = cadet.name if cadet else "Unknown"
        
        attendance_list.append({
            'id': attendance.id,
            'cadet_id': attendance.cadet_id,
            'cadet_name': cadet_name,
            'date': attendance.date.strftime('%Y-%m-%d'),
            'time': attendance.time.strftime('%H:%M:%S'),
            'batch': attendance.batch,
            'discarded_at': attendance.discarded_at.strftime('%Y-%m-%d %H:%M:%S') if attendance.discarded_at else None,
            'discard_reason': attendance.discard_reason
        })
    
    return jsonify({'success': True, 'discarded_attendance': attendance_list})

@app.route('/admin/discarded_attendance')
def admin_discarded_attendance():
    """Admin page to view discarded attendance"""
    if 'user_id' not in session or session['role'] != 'admin':
        return redirect(url_for('index'))
    
    return render_template('admin_discarded_attendance.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

def migrate_database():
    """Add new columns to existing database"""
    try:
        from sqlalchemy import column, text
        from sqlalchemy.exc import OperationalError
        
        # Try to query the cadet is_deleted column
        try:
            db.session.query(Cadet.is_deleted).first()
        except OperationalError:
            print("Adding is_deleted columns to cadets table...")
            db.session.execute(text('ALTER TABLE cadet ADD COLUMN is_deleted BOOLEAN DEFAULT 0'))
            db.session.execute(text('ALTER TABLE cadet ADD COLUMN deleted_at DATETIME'))
            db.session.execute(text('ALTER TABLE cadet ADD COLUMN deleted_by INTEGER'))
            db.session.commit()
            print("Cadets migration completed!")
        
        # Try to query the attendance is_discarded column
        try:
            db.session.query(Attendance.is_discarded).first()
        except OperationalError:
            print("Adding discard columns to attendance table...")
            db.session.execute(text('ALTER TABLE attendance ADD COLUMN is_discarded BOOLEAN DEFAULT 0'))
            db.session.execute(text('ALTER TABLE attendance ADD COLUMN discarded_at DATETIME'))
            db.session.execute(text('ALTER TABLE attendance ADD COLUMN discarded_by INTEGER'))
            db.session.execute(text('ALTER TABLE attendance ADD COLUMN discard_reason TEXT'))
            db.session.commit()
            print("Attendance migration completed!")
        
        print("Database migration completed successfully!")
    except Exception as e:
        print(f"Database migration error: {e}")

def initialize_face_recognition_system():
    """Initialize the enhanced face recognition system"""
    print("Initializing face recognition system...")
    
    try:
        if ENHANCED_FEATURES_AVAILABLE:
            # Initialize KNN classifier with existing data
            success, message = enhanced_face_recognition_v2.initialize_knn()
            if success:
                print(f"KNN classifier: {message}")
            else:
                print(f"KNN classifier: {message}")
            
            # Try to load YOLO model
            success, message = enhanced_face_recognition_v2.load_yolo_model()
            if success:
                print(f"YOLO model: {message}")
            else:
                print(f"YOLO model: {message}")
            
            # Initialize OpenCV cascade
            success, message = enhanced_face_recognition_v2.load_opencv_cascade()
            if success:
                print(f"OpenCV cascade: {message}")
            else:
                print(f"OpenCV cascade: {message}")
                
            print("Enhanced face recognition system initialization completed!")
        else:
            print("Enhanced features not available. Using basic face recognition system.")
            # Initialize basic OpenCV cascade
            success, message = enhanced_face_recognition.load_opencv_cascade()
            if success:
                print(f"Basic OpenCV cascade: {message}")
            else:
                print(f"Basic OpenCV cascade: {message}")
        
        print("Face recognition system initialization completed!")
        return True
        
    except Exception as e:
        print(f"Error initializing face recognition system: {e}")
        return False

if __name__ == '__main__':
    with app.app_context():
        # Run database migration
        migrate_database()
        
        db.create_all()
        
        # Initialize face recognition system
        initialize_face_recognition_system()
        
        # Create sample users if they don't exist
        if not User.query.first():
            staff_user = User(username='staff', password='staff123', role='staff', institute='Institute A')
            admin_user = User(username='admin', password='admin123', role='admin', institute='Admin Institute')
            db.session.add(staff_user)
            db.session.add(admin_user)
            db.session.commit()
            print("Sample users created!")
    
    app.run(debug=True, port=5001)