#!/usr/bin/env python3
"""
Simple test script to verify the Flask app works correctly.
"""

import requests
import json
import time

def test_flask_app():
    """Test the Flask application endpoints"""
    base_url = "http://localhost:5000"
    
    print("🧪 Testing Flask Application...")
    print("=" * 50)
    
    try:
        # Test 1: Health check
        print("1. Testing health endpoint...")
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ Health check passed: {health_data}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
        
        # Test 2: Load model
        print("2. Testing model loading...")
        response = requests.post(f"{base_url}/load_model", json={})
        if response.status_code == 200:
            load_data = response.json()
            print(f"✅ Model loading: {load_data['message']}")
        else:
            print(f"❌ Model loading failed: {response.status_code}")
            return False
        
        # Wait for models to fully load
        print("   Waiting for models to load...")
        time.sleep(5)  # Increased wait time
        
        # Check health again to confirm models are loaded
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            if not health_data.get('all_components_loaded', False):
                print("   ⚠️ Models still loading, waiting a bit more...")
                time.sleep(3)
                response = requests.get(f"{base_url}/health")
                health_data = response.json()
                if not health_data.get('all_components_loaded', False):
                    print("❌ Models failed to load completely")
                    return False
                else:
                    print("✅ Models loaded successfully")
            else:
                print("✅ Models loaded successfully")
        else:
            print("❌ Could not check model status")
            return False
        
        # Test 3: Test model
        print("3. Testing model functionality...")
        response = requests.post(f"{base_url}/test_model", json={})
        if response.status_code == 200:
            test_data = response.json()
            print(f"✅ Model test: {test_data['message']}")
            print(f"   Components: {test_data['components_loaded']}")
        else:
            print(f"❌ Model test failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"   Error: {response.text}")
            return False
        
        # Test 4: Generate single story
        print("4. Testing single story generation...")
        test_story = "The rain poured as Maya opened the letter..."
        response = requests.post(f"{base_url}/generate", json={
            'starter_text': test_story,
            'strategy': 'zero_shot',
            'max_tokens': 80,
            'temperature': 0.7
        })
        if response.status_code == 200:
            gen_data = response.json()
            print(f"✅ Single generation: {gen_data['strategy']}")
            print(f"   Continuation: {gen_data['continuation'][:100]}...")
            if 'metrics' in gen_data:
                print(f"   Metrics: {gen_data['metrics']}")
        else:
            print(f"❌ Single generation failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"   Error: {response.text}")
            return False
        
        # Test 5: Generate all strategies
        print("5. Testing all strategies generation...")
        response = requests.post(f"{base_url}/generate_all", json={
            'starter_text': test_story,
            'max_tokens': 80,
            'temperature': 0.7
        })
        if response.status_code == 200:
            all_data = response.json()
            print(f"✅ All strategies generation successful")
            for strategy, result in all_data['results'].items():
                print(f"   {strategy}: {result['continuation'][:50]}...")
        else:
            print(f"❌ All strategies generation failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"   Error: {response.text}")
            return False
        
        print("\n🎉 All tests passed! Flask application is working correctly.")
        return True
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to Flask app. Make sure it's running on http://localhost:5000")
        return False
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_flask_app()
    if success:
        print("\n✅ Flask application is ready to use!")
        print("Open http://localhost:5000 in your browser")
    else:
        print("\n❌ Flask application has issues. Check the logs above.")
