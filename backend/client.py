import os
# Force TensorFlow to hide INFO and WARNING logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
# Disable the oneDNN custom operations warning
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import logging
# Mute Flower's warning logs
logging.getLogger("flwr").setLevel(logging.ERROR)

import flwr as fl
import tensorflow as tf

# Changed from 'backend.model' to 'model' so Python can find it locally
from model import create_model, load_data

print("Loading local hospital data...")
# Load the data and the model we built earlier
(x_train, y_train), (x_test, y_test) = load_data()
model = create_model()

# Define the Flower Client
class FedMedHospitalClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        # Return the current local model weights to the server
        return model.get_weights()

    def fit(self, parameters, config):
        # Receive weights from the server and update local model
        model.set_weights(parameters)
        print("\n--- Training on Local Patient Data ---")
        # Train locally for 1 epoch (to keep the simulation fast)
        model.fit(x_train, y_train, epochs=1, batch_size=32, validation_split=0.1)
        # Send the updated weights and the number of data points back to server
        return model.get_weights(), len(x_train), {}

    def evaluate(self, parameters, config):
        # Receive updated global weights and evaluate on local test data
        model.set_weights(parameters)
        print("\n--- Evaluating Global Model ---")
        loss, accuracy = model.evaluate(x_test, y_test)
        return loss, len(x_test), {"accuracy": accuracy}

if __name__ == "__main__":
    print("Starting FedMed Hospital Client Node...")
    # Connect to the central server using the CORRECT class name!
    fl.client.start_client(server_address="127.0.0.1:8080", client=FedMedHospitalClient().to_client())