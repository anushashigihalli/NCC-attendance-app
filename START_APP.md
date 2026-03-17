# Start the Attendance App (Basic Version)

## Current Status
The app is now configured to work with basic dependencies that are already installed. Enhanced features (KNN face recognition, voice output) are available but optional.

## Quick Start

### 1. Run the App
```bash
python app.py
```

### 2. Open Web Interface
Go to: **http://localhost:5000**

### 3. Login
- **Staff**: username=`staff`, password=`staff123`
- **Admin**: username=`admin`, password=`admin123`

## What Works Now

✅ **Basic Face Recognition** - Uses OpenCV for face detection  
✅ **Cadet Registration** - Add cadets with photos  
✅ **Attendance Taking** - Mark attendance via webcam  
✅ **Admin Reports** - View and export attendance reports  
✅ **All Original Features** - The system works exactly as before  

## Enhanced Features (Optional)

The enhanced features from the GitHub integration are available but optional:
- KNN-based face recognition (more accurate)
- Voice confirmations
- Real-time face sampling
- Background processing

To enable enhanced features, install:
```bash
pip install scikit-learn pywin32
```

Then restart the app. The enhanced features will activate automatically.

## File Structure
```
c:/5th SEM/NCC/
├── app.py                 # Main Flask application
├── face_recognition_enhanced.py  # Basic face recognition
├── enhanced_face_recognition_v2.py  # KNN features (optional)
├── background_face_processor.py    # Background processing (optional)
├── templates/            # Web interface templates
├── static/cadet_images/  # Stored cadet photos
└── instance/attendance.db # Database
```

## Troubleshooting

### If webcam doesn't work:
- Check camera permissions
- Ensure no other app is using the camera
- Try refreshing the browser

### If face recognition fails:
- Ensure good lighting
- Position face clearly in camera
- Use high-quality photos for cadet registration

### For enhanced features:
```bash
pip install scikit-learn pywin32
```

## Next Steps
1. **Register cadets**: Staff → Add New Cadet
2. **Take attendance**: Staff → Take Attendance  
3. **View reports**: Admin → View Reports
4. **Enable enhanced features** (optional): Install scikit-learn

The app is ready to use with all basic functionality working!