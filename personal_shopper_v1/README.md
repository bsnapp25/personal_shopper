# Personal Shopper: Prototype

A local "personal shopper" for an Amazon wish list. You give it an Amazon link and a
label (**Need / Want / Gift**). It saves the item, then a small LLM agent searches a list
of **approved retailer sites** for the same product and for similar products. The results
go into a SQLite database with six fields: item name, date added, price, Category,
best deal found, and a link from every approved site so you can check it yourself.

---
## Requirements

- macOS on Apple Silicon (developed on a 2024 Mac mini with 16 GB unified memory)
- Python 3.10 or newer
- About 10 GB of free disk space for the model download
- About 10 GB of memory while the model runs, so close other memory-heavy apps

Everything except the model uses only the Python standard library.
## Running it

```bash
#Setup
git clone https://github.com/bsnapp25/personal_shopper.git
cd personal_shopper/personal_shopper_v1
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U mlx-lm pytest #Need pytest because running tests

#Run
python shopper.py add "amazon_url" -c Need #test list

#DO NOT RUN, currently blocked
MODE=real python shopper.py add "amazon_url" -c Need #real list

#Results
python shopper.py list #test list
MODE=real python shopper.py list #real list
```
TEST AMAZON URL's
https://www.amazon.com/dp/B0CJZMP7L1
https://www.amazon.com/dp/B07FDJMC9Q
https://www.amazon.com/dp/B00NHQFA1I
https://www.amazon.com/dp/B0716XQ6R3
https://www.amazon.com/dp/B00Q7OAKQK

Currenlty the test model has to be ran instead of the live model becuase Amazon, Walmart, and Target all reject programs from scraping their data. 
## Settings

All limits and settings are in `personal_shopper/config.py`. A few worth knowing:

| Setting | Value | Meaning |
|---|---|---|
| `DEFAULT_APPROVED_SITES` | target.com, walmart.com | starting sites for a **new** database (after that, use `sites add/remove`) |
| `MAX_PRICE` | 1000 | items priced at $1,000 or more are rejected |
| `ENABLE_BETTER` | False | the "suggest a better product" feature (`better` command) is built but switched off |
| `MODEL_TIMEOUT_S` | 120 | after this many seconds, the model call is abandoned and the rule-based fallback runs |
```



