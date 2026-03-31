import os
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get the connection string from environment variable
connect_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
container = "climate-data"

if not connect_str:
    raise ValueError("AZURE_STORAGE_CONNECTION_STRING not found in environment variables")

blob_service = BlobServiceClient.from_connection_string(connect_str)
container_client = blob_service.get_container_client(container)

with open("data/climate_change_dataset.csv", "rb") as data:
    container_client.upload_blob(
        "climate_change_dataset.csv",
        data,
        overwrite=True
    )

print("☁ Uploaded to Azure Blob")
