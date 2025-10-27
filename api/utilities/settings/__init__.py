"""Centralized application settings.

Add configuration constants here so they can be reused across modules.
"""

import os
import logging

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

# Logging
LOG_DIR = os.path.join(BASE_DIR)
LOG_FILENAME = "app.log"
LOG_PATH = os.path.join(LOG_DIR, LOG_FILENAME)
LOG_LEVEL = logging.INFO


