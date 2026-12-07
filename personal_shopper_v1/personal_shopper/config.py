"""Houses common settings for Personal Shopper.
Contains every limit that a stage boundary enforces.
The data contracts, validation codes, and write up point to the same place.
Enviroment variables can be overridden in the terminal.

"""
##Using mlx-community/Qwen3.5-9B-8Bit model

from __future__ import annotations
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

#Storage both test and real
#mode expected in the command line when ready to run
SHOPPER_MODE = os.environ.get("MODE", "test")

if SHOPPER_MODE == "real":
    DB_PATH      = ROOT / "data" / "emmas_wish_list.db"
    LOG_PATH     = ROOT / "logs" / "runs.jsonl"
    FIXTURES_DIR = ROOT / "products"
elif SHOPPER_MODE == "test":
    DB_PATH      = ROOT / "data" / "shopper.db"
    LOG_PATH     = ROOT / "logs" / "testruns.jsonl"
    FIXTURES_DIR = ROOT / "products" / "test"
else:
    raise ValueError(f"MODE must be 'test' or 'real', got {SHOPPER_MODE!r}")

#SHOPPER_DB/LOG/FIXTURES are expected in the command line
#DB_PATH_TEST = Path(os.environ.get("SHOPPER_DB", ROOT / "data" / "shopper.db"))
#DB_PATH_REAL = Path(os.environ.get("emmas_wish_list", ROOT / "data" / "emmas_wish_list.db"))
#LOG_PATH_TEST = Path(os.environ.get("SHOPPER_LOG", ROOT / "logs" / "testruns.jsonl"))
#LOG_PATH_REAL = Path(os.environ.get("shop_log", ROOT / "logs" / "runs.jsonl"))
#FIXTURES_DIR_TEST = Path(os.environ.get("SHOPPER_FIXTURES", ROOT / "fixtures"))
#FIXTURES_DIR_REAL = Path(os.environ.get("product", ROOT / "Products"))

#Seeded into the approved_sites table the first time the database is created
#After that, the list is managed with `python shopper.py sites add/remove`
#CHANGE NAMES HERE
DEFAULT_APPROVED_SITES = ["target.com", "walmart.com"]

#Model
#Will be using the mlx-community/Qwen3.5-9B-8Bit model from Huggingface.co
MODEL = os.environ.get("SHOPPER_MODEL", "mlx-community/Qwen3.5-9B-8bit")
DEFAULT_BACKEND = "mlx"

MODEL_MAX_TOKENS = int(os.environ.get("SHOPPER_MAX_TOKENS", 400))   #per model call
MODEL_TEMPERATURE = 0.0                                             #Repeatable
MODEL_TIMEOUT_S = float(os.environ.get("SHOPPER_TIMEOUT", 120))     #per model call

#Agent loop
AGENT_MAX_STEPS = 8            #model turns per task before giving up
AGENT_MAX_PARSE_RETRIES = 2    #consecutive non-JSON replies tolerated
TOOL_RESULT_MAX_CHARS = 2500   #tool output shown to the model is truncated past this

#Input validation (Boundary: Input -> Validation)
MAX_URL_LEN = 2048
ALLOWED_CATEGORIES = ("Need", "Want", "Gift")
AMAZON_SHORT_HOSTS = ("amzn.to", "a.co", "amzn.com", "amzn.eu")

#Product contract (Boundary: Fetch tool -> Model)
#Safety Checks, what the model reads
MAX_TITLE_LEN = 300
MAX_PRICE = 1_000.0
MAX_FEATURES = 5
STORED_NAME_LEN = 50

#Similarity Search
SEARCH_TOP_K = 4               #listings returned per search_retailer call
SEARCH_MIN_SCORE = 0.10        #TF-IDF cosine below this is "not a result"
#CHANGE NAME HERE
NEAR_PEER_MIN_SCORE = 0.15     #Listing must be at least this similar to be Similar
EXACT_MIN_OVERLAP = 0.60       #heuristic title overlap for "same product" (mock + fallback)

#If item does not exsit generate search links from approved websites 
SEARCH_URL_TEMPLATES = {
    "target.com": "https://www.target.com/s?searchTerm={q}",
    "walmart.com": "https://www.walmart.com/search?q={q}",
}
GENERIC_SEARCH_TEMPLATE = "https://www.google.com/search?q=site%3A{domain}+{q}"

##Allows for the better feature to be turned on and off
ENABLE_BETTER = False
