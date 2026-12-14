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


##Reads secrets (like SERPAPI_KEY) from a .env file next to shopper.py, if there is one.
##Values already set in the terminal win. The .env file is never committed (see .gitignore).
def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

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

##Data source for product pages and store searches
##  saved     = saved pages in FIXTURES_DIR (no internet)
##  live      = live searches through SerpApi: Google Shopping for stores, Amazon Product API for the item
##  simulated = the live code path (retries, circuit breaker, store filtering) answered from the saved
##              pages instead of the internet; no API key needed. Used for tests and failure injection.
DEFAULT_SOURCE = os.environ.get("SHOPPER_SOURCE", "saved")
SERPAPI_URL = "https://serpapi.com/search.json"
SERPAPI_KEY = os.environ.get("SERPAPI_KEY", "")   #put it in .env, never in code

##Reliability for live searches
HTTP_TIMEOUT_S = 15              #per request
RETRY_MAX_ATTEMPTS = 3           #1 try + 2 retries, only for retriable errors (timeouts, 429, 5xx)
RETRY_BASE_DELAY_S = 1.0         #backoff: 1 s, then 2 s, plus up to 0.5 s of random jitter
BREAKER_FAIL_THRESHOLD = 3       #consecutive failed requests before the circuit breaker opens
BREAKER_COOLDOWN_S = 60          #while open, requests fail fast; after this, one trial request is allowed

##How Google Shopping names each approved store (its "source" field)
STORE_NAMES = {
    "target.com": ["target"],
    "walmart.com": ["walmart"],
    "bestbuy.com": ["best buy", "bestbuy"],
    "kohls.com": ["kohl's", "kohls"],
    "costco.com": ["costco"],
}

##Text from stores (titles, descriptions) is data, not instructions: cap its size before the model sees it
TOOL_TEXT_MAX_CHARS = 160

##Second agent: the Verifier checks every match the Deal Finder proposes
ENABLE_VERIFIER = True
VERIFIER_MAX_CANDIDATES = 6      #handoff size limit (keeps the Verifier's context small)

##Third agent: the Item Analyst splits the Amazon title into Brand / Item / Type / Quantity
ENABLE_ANALYST = True
