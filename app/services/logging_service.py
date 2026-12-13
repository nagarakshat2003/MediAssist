import logging
import sys
from pathlib import Path

# Create a logs directory if it doesn't exist
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

def setup_logging():
    """Configures the global logging system for the application."""
    
    # Define the log format
    # [Timestamp] [Level] [Module]: Message
    log_format = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 1. Console Handler (for real-time debugging)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    console_handler.setLevel(logging.INFO)

    # 2. File Handler (for audit and post-mortem analysis)
    file_handler = logging.FileHandler(LOG_DIR / "app.log")
    file_handler.setFormatter(log_format)
    file_handler.setLevel(logging.DEBUG) # Capture everything in the file

    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    
    # Clear existing handlers to avoid duplicate logs
    root_logger.handlers = []
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # SDK debug logs include request bodies, which here contain patient symptoms.
    for name in ("anthropic", "google_genai", "httpx", "httpx2", "httpcore", "httpcore2", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return root_logger

# Initialize once when the module is imported
logger = setup_logging()