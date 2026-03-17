# 🧑‍🎓 NCC Facial Recognition Attendance System

A modern, web-based attendance tracking application designed specifically for NCC (National Cadet Corps) units, utilizing edge AI and facial recognition to streamline the attendance process. Built with simplicity, speed, and accuracy in mind.

## 🌟 Key Features

### 👮 Staff Portal
- **Facial Recognition Attendance**: Instantly mark cadet attendance using a live webcam feed.
- **Cadet Management**: Seamlessly add new cadets along with their reference photographs directly from the browser.
- **Cadet Rosters**: View and manage the complete list of all registered cadets in the system.

### 🛡️ Admin Dashboard
- **Comprehensive Reporting**: View detailed attendance logs and analytics.
- **Advanced Filtering**: Filter attendance data by specific institutes, batches, and custom date ranges.
- **Data Export**: Download attendance reports instantly as CSV files for official record-keeping.

---

## 🛠️ Technology Stack

- **Backend Architecture**: Python & Flask Framework
- **Computer Vision**: OpenCV (Open Source Computer Vision Library)
- **Database**: SQLite (Lightweight, serverless relational database)
- **Frontend**: Responsive HTML5, CSS3, and Vanilla JavaScript

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed on your system.

### Installation

1. Clone this repository to your local machine:
   ```bash
   git clone https://github.com/anushashigihalli/NCC-attendance-app.git
   cd NCC-attendance-app
   ```

2. Install the required Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

You can easily start the application locally by executing the provided batch script:

**On Windows:**
```bash
.\run_app.bat
```

Alternatively, you can run the Flask server directly:
```bash
python app.py
```

The application will be accessible in your web browser at: `http://localhost:5000`

---

## 🔐 System Access Credentials

For demonstration and testing purposes, you can use the following default credentials. *(Note: These should be changed in a production deployment).*

**Staff Portal:**
- **Username:** `staff`
- **Password:** `staff123`

**Admin Portal:**
- **Username:** `admin`
- **Password:** `admin123`

---

## 📖 User Guide

### For Staff Members:
1. Navigate to the login page and enter the Staff credentials.
2. From your personal dashboard, you have three primary actions:
   - **Take Attendance**: Opens the webcam interface. Simply have the cadet look at the camera to automatically log their attendance.
   - **Add New Cadet**: Register a new cadet by filling out their details and capturing their reference photo.
   - **View Cadet List**: Browse the database of currently enrolled cadets.

### For Administrators:
1. Log in using the Admin credentials.
2. Navigate to "View Reports" from your dashboard.
3. Utilize the filtering tools to isolate specific data:
   - Filter by specific Institute or select "All Institutes".
   - Optionally filter by Batch name.
   - Define a Start and End Date range.
4. Click **"Filter Reports"** to view the results on-screen, and **"Download CSV"** to export the ledger.

---

## ⚠️ Security Notice

This application is currently configured for demonstration purposes. Before deploying to a live, internet-facing production environment, the following security enhancements are strongly recommended:

- Implementation of secure password hashing algorithms (e.g., bcrypt).
- Transitioning to a production-grade database (e.g., PostgreSQL or MySQL).
- Integration of a robust face-encoding library (e.g., `dlib` or `face_recognition`) for higher accuracy in large populations.
- Addition of CSRF protection and rigorous input sanitization.