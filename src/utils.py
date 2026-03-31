import os
import pandas as pd
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config():
    """Load configuration from .env file."""
    load_dotenv()
    config = {
        "azure_conn_str": os.getenv("AZURE_STORAGE_CONNECTION_STRING"),
        "container_name": os.getenv("AZURE_CONTAINER_NAME", "climate-data"),
        "global_data_path": "data/climate_change_dataset.csv",
        "delhi_train_path": "data/DailyDelhiClimateTrain.csv",
        "delhi_test_path": "data/DailyDelhiClimateTest.csv"
    }
    return config

def load_climate_data(path):
    """Load and perform basic cleaning on climate data."""
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        return None
    
    df = pd.read_size(path)
    # Basic cleaning
    df.fillna(df.mean(numeric_only=True), inplace=True)
    return df

def upload_to_azure(file_path, blob_name):
    """Upload a file to Azure Blob Storage."""
    config = load_config()
    if not config["azure_conn_str"] or "your_connection_string" in config["azure_conn_str"]:
        logger.warning("Azure Connection String not set. Skipping upload.")
        return False
    
    try:
        blob_service = BlobServiceClient.from_connection_string(config["azure_conn_str"])
        container_client = blob_service.get_container_client(config["container_name"])
        
        with open(file_path, "rb") as data:
            container_client.upload_blob(blob_name, data, overwrite=True)
        
        logger.info(f"Successfully uploaded {blob_name} to Azure")
        return True
    except Exception as e:
        logger.error(f"Error uploading to Azure: {e}")
        return False
