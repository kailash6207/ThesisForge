import os
from dotenv import load_dotenv

# Find the absolute path to the .env file in this directory
current_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(current_dir, '.env')

load_dotenv(env_path)

# --- Folders ---
DATA_DIR = "./data"
DB_DIR = "./chroma_db"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

# --- Model Settings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- API Key ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Please double-check your .env file.")