
# Name: Tobi Oladunjoye

# Assignment 4 — Track A Report


## Track Declaration

Track A — Text RAG.

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (used for both starter corpus and new items — no API keys required)  
**Starter corpus:** Simple English Wikipedia (`wikipedia/wikipedia`, config `20220301.simple`), ~5,000 passages  
**Generator:** UTSA-hosted Llama (instruction-tuned) endpoint  
**Vector database:** ChromaDB, persistent client, cosine similarity, top-k = 4

----------

## Pipeline Summary

The pipeline consists of three modules:

**Retriever (`retriever.py`):** Given a natural language query, the retriever encodes it with `all-MiniLM-L6-v2` and performs a nearest-neighbor search against a ChromaDB collection using cosine similarity, returning the top-4 most relevant passages with their metadata (title, URL, similarity score).

**Generator (`generator.py`):** The top-4 retrieved passages are assembled into a numbered context block. A grounded system prompt instructs the Llama model to answer exclusively from the provided context and to cite sources using `[1]`, `[2]`, etc. The query and context are sent to the UTSA Llama endpoint, which produces a grounded answer.

**Evaluation (`run_part1.py`, `run_part2.py`):** Each script iterates over a set of queries, retrieves chunks, generates answers, and records results in a structured table (CSV and JSON). A heuristic groundedness check verifies that key words from retrieved passages appear in the generated answer.

----------

## Part 1 EXPERIMENT Results — Baseline Queries (Starter Corpus)


| QID | Query | Top-1 Source (Title) | Top-1 URL | Similarity Scores (top-4) | Answer (first 2 sentences) | Grounded? |
|-----|-------|---------------------|-----------|---------------------------|---------------------------|-----------|
| 1 | What is machine learning and how does it work? | Computer science | https://en.wikipedia.org/wiki/Computer%20science | 0.4556, 0.4532, 0.4389, 0.3551 | I do not know based on the provided context. The provided context does not mention "machine learning" explicitly. | Yes |`
| 2 | Who was Albert Einstein and what did he discover? | Albert Einstein | https://en.wikipedia.org/wiki/Albert%20Einstein | 0.6093, 0.5680, 0.4743, 0.4721 | Albert Einstein was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time. He is best known for developing the theory of relativity and made important contributions to quantum mechanics. | Yes |
| 3 | How does photosynthesis work in plants? | Alismatales | https://en.wikipedia.org/wiki/Alismatales | 0.4150, 0.4028, 0.3918, 0.3725 | I do not know based on the provided context. The provided context does not contain information about the process of photosynthesis in plants. | Yes |
| 4 | What caused World War I? | Black Hand (Serbia) | https://en.wikipedia.org/wiki/Black%20Hand%20%28Serbia%29 | 0.3989, 0.3909, 0.3406, 0.3380 | The provided context does not directly state the cause of World War I, but it mentions the assassination of Archduke Franz Ferdinand in 1914, which is a well-known trigger for the war. According to [1], the Black Hand society was allegedly involved in this assassination. | Yes |
| 5 | Who was Nikola Tesla and what are his inventions? | Alessandro Volta | https://en.wikipedia.org/wiki/Alessandro%20Volta | 0.4352, 0.3973, 0.3920, 0.3704 | I do not know based on the provided context. There is no mention of Nikola Tesla in the provided context entries [1], [2], [3], or [4]. | No |
| 6 | What is the solar system and how many planets does it have? | Asteroid | https://en.wikipedia.org/wiki/Asteroid | 0.4256, 0.3988, 0.3474, 0.3427 | I do not know based on the provided context. The provided context does not contain information about the solar system as a whole or the total number of planets it has. | Yes |
| 7 | What is the history of the Olympic Games? | 1940 Olympics | https://en.wikipedia.org/wiki/1940%20Olympics | 0.4464, 0.4324, 0.4123, 0.3879 | I do not know the full history of the Olympic Games based on the provided context. The context only mentions specific events, such as the 1940 Olympics [1] and Alpine skiing at the Winter Olympics [2], but does not provide a comprehensive history. | Yes |
| 8 | How does the human immune system fight infections? | Neuroimmune system | https://en.wikipedia.org/wiki/Neuroimmune%20system | 0.5367, 0.4432, 0.4318, 0.4113 | I do not know based on the provided context. The provided context does discuss the neuroimmune system [1], neuroimmunology [2], plague as an infectious disease [3], and antigens [4], but does not specifically explain how the immune system fights infections. | Yes |
| 9 | What is democracy and how did it originate? | Politics of Cape Verde | https://en.wikipedia.org/wiki/Politics%20of%20Cape%20Verde | 0.4102, 0.3520, 0.3407, 0.3243 | Democracy is a system of government where power is vested in the people, either directly or through elected representatives. The concept of democracy has evolved over time, but one of its earliest and most influential forms was established during the American Revolution, which occurred between 1765 and 1789 [4]. | Yes |
| 10 | What is the theory of evolution by natural selection? | Evolutionary developmental psychology | https://en.wikipedia.org/wiki/Evolutionary%20developmental%20psychology | 0.5493, 0.4712, 0.4573, 0.4573 | I do not know the full details of the theory of evolution by natural selection based on the provided context, but it is mentioned in [1] as a principle applied to understand human behavior and cognition. In [3], it is noted as a theory independently conceived by Alfred Russel Wallace. | Yes |
---

## Part 2 	Experiment Results (New Items + Cross-Corpus Queries)
| QID | Type | Corpus Retrieved From | Top-1 Source | Similarity Scores (top-4) | Answer (first 2 sentences) | Grounded? |
|-----|------|-----------------------|--------------|---------------------------|---------------------------|-----------|
| Targeted_1 | Targeted | New Items | ai_history.txt | 0.6008, 0.2557, 0.1738, 0.0959 | The major milestones in the history of AI include the conceptual groundwork laid in the 1940s, the proposal of a "universal machine" by Alan Turing, and his landmark 1950 paper. These events mark the early foundations of AI, which has since spanned decades with periods of rapid progress and setbacks known as "AI winters" [1]. | Yes |
| Targeted_2 | Targeted | New Items | fifa_world_cup.txt | 0.6811, 0.2054, 0.1495, 0.1313 | The FIFA World Cup originated in response to the growing popularity of football and the limitations of the Olympic football tournament, which was restricted to amateur players. Jules Rimet, the FIFA president, championed the idea and oversaw the organization of the first tournament [1]. | Yes |
| Targeted_3 | Targeted | New Items | big_bang_theory.txt | 0.6449, 0.1840, 0.1445, 0.1044 | The Big Bang theory is the prevailing cosmological model explaining the origin and evolution of the universe, suggesting it began approximately 13.8 billion years ago from an extremely hot, dense state and has been expanding ever since. The idea of an expanding universe was first proposed by Georges Lemaître and later supported by Edwin Hubble's observations in 1929. | Yes |
| Targeted_4 | Targeted | New Items | mongol_empire.txt | 0.7058, 0.0603, 0.0125, -0.0132 | Genghis Khan, also known as Temüjin, was the founder and first Great Khan of the Mongol Empire. He united the nomadic tribes of the Mongolian steppe and conquered vast territories, creating the largest contiguous land empire in history, stretching from China to Eastern Europe [1]. | Yes |
| Targeted_5 | Targeted | New Items | gen_eng.txt | 0.6660, 0.1417, 0.0459, 0.0111 | CRISPR-Cas9 is a revolutionary gene-editing technology that allows scientists to precisely modify DNA sequences in living organisms. It has transformed biological research and holds enormous promise for treating genetic diseases. | Yes |
| CrossCorpus_1 | Cross-Corpus | Both | Brain (Wikipedia) | 0.4489, 0.3855, 0.3603, 0.3542 | The relationship between neural networks and the human brain is that neural networks are modeled after the structure and function of the brain. The brain is composed of neurons that process and transmit information, and neural networks mimic this using artificial neurons and connections [1]. | Yes |
| CrossCorpus_2 | Cross-Corpus | Starter | Baseball statistics (Wikipedia) | 0.4798, 0.4719, 0.4244, 0.3671 | I do not know based on the provided context. The provided context does not mention how technology has changed the way professional sports are played. | Yes |
| CrossCorpus_3 | Cross-Corpus | Starter | Chemistry (Wikipedia) | 0.3554, 0.3458, 0.3390, 0.3286 | I do not know based on the provided context. While [2] mentions World War II in the context of a game, it does not discuss the role of science during the war. | Yes |
| CrossCorpus_4 | Cross-Corpus | Starter | Athens (Wikipedia) | 0.5109, 0.4298, 0.4226, 0.4063 | I do not know based on the provided context. The provided context does not contain information about the influence of ancient Greek civilization on modern democracy and science. | Yes |
| CrossCorpus_5 | Cross-Corpus | Starter | Attribution of recent climate change (Wikipedia) | 0.4681, 0.3972, 0.3828, 0.3280 | Climate change refers to changes in global temperature and weather patterns over time. According to [1], the main driver of recent climate change is elevated levels of greenhouse gases such as carbon dioxide, produced by human activities. | Yes |
---

## Reflection

### Part 1 Reflection

> **Query 2 (Einstein)** was the strongest retrieval with a top score of 0.6093 and the only query that returned a direct, factual answer. The article was a direct title match.
**Query 5 (Tesla)** is the only one marked No as grounded.  The retriever returned Volta, Ampère, Bell, and Nobel instead of Tesla, so the model correctly said it couldn't answer but didn't ground in the context.
**Most queries returned "I do not know"** and this is actually correct RAG behavior because the model does not hallucinate but it reveals that 5,000 articles from Simple English Wikipedia isn't dense enough to reliably cover all topics.
**Similarity scores are generally low (0.35–0.55)** across the board, which is expected without chunking — whole-article embeddings are diluted across many topics.

### Part 2 Reflection

> **Targeted queries worked very well.** This means that all 5 hit the correct custom document as top-1, with strong scores (0.60–0.71). The model answered confidently and with grounding in all cases. This confirms that the custom written text documents that I wrote are well-differentiated from each other in embedding space.
**Targeted_4 (Genghis Khan) had the highest score overall (0.7058)** and the sharpest drop-off scores (2 through 4) were near zero or even negative (-0.013 for FIFA), meaning the mongol_empire document was overwhelmingly the best match with no close competition.
**Cross-corpus queries mostly fell back to the starter Wikipedia corpus.** This means only CrossCorpus_1 (neural networks) pulled from both, using ai_history.txt as rank-3. The others pulled entirely from Wikipedia, suggesting your custom documents weren't broad enough to compete on those general queries (technology in sports, WWII science, ancient Greece, climate change). Good point to raise in the reflection.
**All 10 Part 2 queries are grounded: Yes**, which is a clean result meaning that the model either answered from context or correctly said "I do not know

### Future Work

> For future work, the highest-impact change will be to do some article splitting/chunking before embedding. We can split articles into 3-5 sentence passages before embedding. Part 1 results show that embedding a whole article produce low similarity scores and the model frequently responded with I don't know even for well known topics in science and sports. Chunking would sharpen embeddings around specific concepts rather than averaging over an entire article, likely surfacing more relevant passages at higher scores.

> Also, for the cross-corpus queries in Part 2, expanding the custom document set to cover topics like ancient Greece, climate change, and WWII science would have given those queries a fighting chance of pulling from the new-items collection, rather than falling back to the starter corpus every time.