#!/usr/bin/env python3
import requests
import json

# Test the new delete cadet functionality
BASE_URL = "http://localhost:5000"

def test_delete_functionality():
    """Test the new delete cadet APIs"""
    print("Testing Delete Cadet Functionality")
    print("=" * 50)
    
    # Create a session to maintain cookies
    session = requests.Session()
    
    # First login as staff
    print("1. Testing staff login...")
    login_data = {"username": "staff", "password": "staff123"}
    login_response = session.post(f"{BASE_URL}/api/login", json=login_data)
    
    if login_response.status_code == 200:
        print("Staff login successful")
        
        # Test viewing cadet list (should show active cadets)
        print("\n2. Testing view cadet list API...")
        cadets_response = session.get(f"{BASE_URL}/api/view_cadet_list")
        
        if cadets_response.status_code == 200:
            cadets_data = cadets_response.json()
            if cadets_data.get('success'):
                print(f"Found {len(cadets_data['cadets'])} cadets")
                if cadets_data['cadets']:
                    test_cadet = cadets_data['cadets'][0]
                    print(f"  - Testing with cadet: {test_cadet['name']} (ID: {test_cadet['cadet_id']})")
                    
                    # Test delete cadet API
                    print(f"\n3. Testing delete cadet API...")
                    delete_data = {"cadet_id": test_cadet['cadet_id']}
                    delete_response = session.post(f"{BASE_URL}/api/delete_cadet", json=delete_data)
                    
                    if delete_response.status_code == 200:
                        delete_result = delete_response.json()
                        if delete_result.get('success'):
                            print(f"Cadet deleted successfully: {delete_result['message']}")
                            
                            # Test viewing deleted cadets
                            print("\n4. Testing view deleted cadets API...")
                            deleted_response = session.get(f"{BASE_URL}/api/view_deleted_cadets")
                            
                            if deleted_response.status_code == 200:
                                deleted_data = deleted_response.json()
                                if deleted_data.get('success'):
                                    print(f"Found {len(deleted_data['deleted_cadets'])} deleted cadets")
                                    
                                    # Test restore cadet API
                                    if deleted_data['deleted_cadets']:
                                        restore_cadet = deleted_data['deleted_cadets'][0]
                                        print(f"\n5. Testing restore cadet API...")
                                        restore_data = {"cadet_id": restore_cadet['cadet_id']}
                                        restore_response = session.post(f"{BASE_URL}/api/restore_cadet", json=restore_data)
                                        
                                        if restore_response.status_code == 200:
                                            restore_result = restore_response.json()
                                            if restore_result.get('success'):
                                                print(f"Cadet restored successfully: {restore_result['message']}")
                                                print("\nAll delete functionality tests PASSED!")
                                            else:
                                                print(f"Restore failed: {restore_result.get('message')}")
                                        else:
                                            print(f"Restore API error: {restore_response.status_code}")
                                    else:
                                        print("No deleted cadets to test restore")
                                else:
                                    print(f"View deleted cadets failed: {deleted_data.get('message')}")
                            else:
                                print(f"View deleted cadets API error: {deleted_response.status_code}")
                        else:
                            print(f"Delete failed: {delete_result.get('message')}")
                    else:
                        print(f"Delete API error: {delete_response.status_code}")
                else:
                    print("No cadets found to test delete functionality")
            else:
                print(f"View cadet list failed: {cadets_data.get('message')}")
        else:
            print(f"View cadet list API error: {cadets_response.status_code}")
    else:
        print(f"Login failed: {login_response.status_code}")

if __name__ == "__main__":
    test_delete_functionality()