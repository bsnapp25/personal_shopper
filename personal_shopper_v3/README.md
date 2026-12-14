# Personal Shopper: Final
---
## Requirements

- macOS on Apple Silicon (developed on a 2024 Mac mini with 16 GB unified memory)
- Python 3.10 or newer
- About 10 GB of free disk space for the model download
- About 10 GB of memory while the model runs, so close other memory-heavy apps
- SerpApi Key 

Everything except the model uses only the Python standard library.
## Setup

```bash
#Setup
git clone https://github.com/bsnapp25/personal_shopper.git
cd personal_shopper/personal_shopper_v3
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U mlx-lm pytest #Need pytest because running tests

```


## Set Up Live search (Google Shopping through SerpApi)

The live source never scrapes store pages. It calls SerpApi, which returns Google Shopping results
(for Target and Walmart) and Amazon product details as JSON.

1. Make a free account at https://serpapi.com and copy your API key.
2. In the `personal_shopper_v3` folder: `cp .env.example .env`, then put the key after `SERPAPI_KEY=`. 
3. Run with `--source live` (global options go **before** the command):


If `.env.example` is missing, create `.env` directly instead:
```bash 
   printf 'SERPAPI_KEY=\n# SHOPPER_SOURCE=live\n' > .env
   open -e .env
   ```
Fill in your key after `SERPAPI_KEY=` (no quotes or spaces) and save.

## Run IT
TEST AMAZON URL's
https://www.amazon.com/dp/B0CJZMP7L1
https://www.amazon.com/dp/B07FDJMC9Q
https://www.amazon.com/dp/B00NHQFA1I
https://www.amazon.com/dp/B0716XQ6R3
https://www.amazon.com/dp/B00Q7OAKQK

By default the shopper reads saved pages (`--source saved`), because Amazon, Walmart and Target
reject programs that scrape their pages. Live prices come through a search API instead (below).

```bash
#test pages
python shopper.py add "amazon_url" -c Need #test list


#Live Search
python shopper.py --source live add "amazon_url" -c Want 

#Common tools
python shopper.py list    #show list
python shopper.py refresh 1 #refresh list

```
- Any Amazon product works in live mode, not just the five test items.
- Each `add` uses about 2 searches (one Amazon lookup + one Google Shopping search shared by all stores).
- Store links in live mode go to the Google Shopping product page that lists that store's offer.
- Reliability: 15 s timeout per request; 2 retries with backoff (1 s, 2 s) for timeouts, HTTP 429 and 5xx;
  a circuit breaker that stops calling the service for 60 s after 3 failed requests in a row.
  A bad key is not retried. Any failure shows up as `Confidence: LOW` with a note saying which store failed.

`--source simulated` runs the same live code (retries, breaker, store filtering) but answers from the saved
pages, so it needs no key or internet. The failure injections below use it.

## Reseting the Database
```bash
## Starting over

To clear the test list:
python scripts/clear_test_data.py --keep-log
```
It only works when `MODE=test`, and it asks before deleting anything. Leave out` --keep-log` to also delete the test run log. Add `--yes` to skip the question. 

## Tests

```bash
python -m pytest -q # 87 passed, 2 skipped (the "better" tests, while that feature is off)
```

## Settings

All limits and settings are in `personal_shopper/config.py`. A few worth knowing:

| Setting | Value | Meaning |
|---|---|---|
| `DEFAULT_APPROVED_SITES` | target.com, walmart.com | starting sites for a **new** database (after that, use `sites add/remove`) |
| `MAX_PRICE` | 1000 | items priced at $1,000 or more are rejected |
| `ENABLE_BETTER` | False | the "suggest a better product" feature (`better` command) is built but switched off |
| `MODEL_TIMEOUT_S` | 120 | after this many seconds, the model call is abandoned and the rule-based fallback runs |
| `ENABLE_ANALYST` | True | the Item Analyst; set False to search with the start of the title instead |
| `ENABLE_VERIFIER` | True | the second agent; set False to run the Deal Finder alone |
| `DEFAULT_SOURCE` | saved | where data comes from: `saved`, `live` or `simulated` (or set `SHOPPER_SOURCE`) |
| `RETRY_MAX_ATTEMPTS` | 3 | live searches: 1 try + 2 retries, for retriable errors only |
| `BREAKER_FAIL_THRESHOLD` / `BREAKER_COOLDOWN_S` | 3 / 60 | live searches: the circuit breaker |
