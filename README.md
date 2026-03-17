# Facial Recognition Attendance System

This is a web-based attendance system that uses facial recognition to mark attendance. The system has two user roles: Staff and Admin, each with different functionalities.

## Features

### Staff Role
- Add new cadets with their photos
- View the list of all registered cadets
- Take attendance using facial recognition via webcam

### Admin Role
- View attendance reports
- Filter reports by institute, batch, and date range
- Download reports as CSV files

## Installation

1. Clone or download this repository
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Running the Application

1. Run the Flask application:
   ```
   python app.py
   ```

2. Open your web browser and go to `http://localhost:5000`

## Login Credentials

### Staff Login
- Username: `staff`
- Password: `staff123`

### Admin Login
- Username: `admin`
- Password: `admin123`

## How to Use

### For Staff:
1. Login with staff credentials
2. From the dashboard, you can:
   - Click "Take Attendance" to open the webcam and scan a cadet's face
   - Click "View Cadet List" to see all registered cadets
   - Click "Add New Cadet" to register a new cadet with their photo

### For Admin:
1. Login with admin credentials
2. From the dashboard, click "View Reports"
3. Use the filter options to generate reports:
   - Select an institute or leave as "All Institutes"
   - Enter a batch name (optional)
   - Select date range
   - Click "Filter Reports"
4. Click "Download CSV" to export the report

## Technical Details

- Built with Python Flask for the backend
- Uses OpenCV for image processing
- SQLite database for storing user, cadet, and attendance data
- Responsive HTML/CSS/JavaScript frontend

## Note

This is a demonstration application. In a production environment, you would need to:
- Implement proper user authentication and password hashing
- Add more robust error handling
- Implement a complete facial recognition system using libraries like dlib or face_recognition
- Add data validation and sanitization
- Implement proper security measures