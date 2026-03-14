# ================================
# Kaggle GenAI Startup Utility
# ================================

import os
import torch
from kaggle_secrets import UserSecretsClient

def setup_environment():

    # Install libraries
    os.system(
        "pip -q install langchain langchain-community langchain-openai "
        "transformers accelerate sentence-transformers faiss-cpu chromadb"
    )

    # Load secrets
    client = UserSecretsClient()

    secrets = [
        "GOOGLE_API_KEY",
        "HF_TOKEN",
        "TAVILY_API_KEY",
        "LANGSMITH_API_KEY"
    ]

    for key in secrets:
        try:
            os.environ[key] = client.get_secret(key)
            print(f"{key} loaded")
        except:
            pass

    # GPU info
    print("\n===== GPU INFO =====")

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("Memory:", round(torch.cuda.get_device_properties(0).total_memory/1e9,2), "GB")
    else:
        print("GPU not detected")