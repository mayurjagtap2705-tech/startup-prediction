import pickle
import numpy as np

# Load files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

def predict_startup(rd, admin, marketing, state):
    
    # Encode state
    state_encoded = encoder.transform([state])[0]
    
    # Create input array
    data = np.array([[rd, admin, marketing, state_encoded]])
    
    # Scale
    data_scaled = scaler.transform(data)
    
    # Predict
    result = model.predict(data_scaled)[0]
    
    return "Safe to Invest ✅" if result == 1 else "Not Safe ❌"


# Example
if __name__ == "__main__":
    prediction = predict_startup(150000, 130000, 300000, "California")
    print(prediction)