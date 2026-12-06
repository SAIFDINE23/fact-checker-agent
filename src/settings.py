import os

from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")
MAX_SEARCH_RESULTS = 3
MAX_ITER = 2
CONFIDENCE_THRESHOLD = 0.7
