"""Configuration management."""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    TESSERACT_PATH: str = os.getenv("TESSERACT_PATH", "/usr/bin/tesseract")
    PADDLE_MODEL_DIR: str = os.getenv("PADDLE_MODEL_DIR", "./models/paddle")
    EASYOCR_MODEL_DIR: str = os.getenv("EASYOCR_MODEL_DIR", "./models/easyocr")

def load_config() -> Config:
    return Config()