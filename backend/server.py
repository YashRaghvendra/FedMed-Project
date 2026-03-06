import os
# Force TensorFlow to hide INFO and WARNING logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
# Disable the oneDNN custom operations warning
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import flwr as fl

def main():
    print("🏥 Starting FedMed Central Aggregation Server...")
    
    # Define the Federated Averaging (FedAvg) strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,         # Train on all available clients
        fraction_evaluate=1.0,    # Evaluate on all available clients
        min_fit_clients=2,        # Wait for at least 2 hospitals before training
        min_evaluate_clients=2,   # Wait for at least 2 hospitals before evaluating
        min_available_clients=2,  # Total number of clients we expect to connect
    )

    # Start the server (Runs for 3 global rounds for our simulation)
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )

if __name__ == "__main__":
    main()