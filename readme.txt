# 1. Install dependencies
pip install -r requirements.txt

# 2. Ingest ~5,000 Wikipedia articles into Chroma (starter corpus)
python ingest_corpus.py

# 3. Run Part 1 — 10 baseline queries
python run_part1.py

# 4. Ingest your 5 custom .txt files into the second Chroma collection
python ingest_new_docs.py

# 5. Run Part 2 — 5 targeted + 5 cross-corpus queries
python run_part2.py