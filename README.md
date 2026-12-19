# Task 2 - AI Investigation Agent
Demo link:
https://drive.google.com/file/d/1u3DUmkTZIj6wAv31hIconmc8lZupVlMY/view?usp=sharing

A single LangGraph agent that **investigates** a question over a document collection instead of
just retrieving and answering. It plans, searches several times, reads articles, connects
entities across documents, records verified findings, and answers with citations. If the
documents do not contain the answer, it says so.

* **Framework:** LangGraph (hand-built ReAct loop) + LangChain tools
* **Retrieval:** FAISS + `all-MiniLM-L6-v2` embeddings (local, free) + exact keyword search
* **LLM:** any chat model with tool calling (OpenAI, Anthropic, Gemini, Groq) via `.env`
* **Dataset:** [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) (~600 news articles, 2,556 multi-hop questions)

## Setup

```bash
git clone <your-repo-url> && cd <repo>/Task-2
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then add ONE API key and set LLM_PROVIDER / LLM_MODEL
python -m investigator.ingest      # downloads MultiHop-RAG, builds the FAISS index (a few minutes on CPU)
```

Quick smoke test with fewer articles: `python -m investigator.ingest --limit 100`.
If the Hugging Face download is blocked, place `corpus.json` locally and run
`python -m investigator.ingest --corpus path/to/corpus.json`.

## Usage

```bash
python main.py                                   # interactive CLI, shows every tool call
python main.py -q "Do the articles from TechCrunch and The Verge report on the same company?"
python main.py -q "..." --quiet                  # final answer only
python run_samples.py                            # runs 4 real dataset questions -> sample_outputs.md
python evaluate.py --n 20                        # mini benchmark -> accuracy + evidence recall
```

## How the agent works

```
                 +-----------+   tool calls?   +-----------------+
 question  --->  |   agent   | --------------> |      tools      |
                 |  (LLM)    | <-------------- | search_documents|
                 +-----------+   observations  | keyword_search  |
                       | no tool call           | get_document    |
                       v                        | record_finding  |
                 final answer + [Dxxxx] cites   | review_findings |
                                                +-----------------+
```

1. **Understand** - the system prompt makes the LLM break the question into entities and facts.
2. **Search** - `search_documents` (semantic, optional publisher filter) and `keyword_search`
   (exact names over full text) return passages tagged with ids such as `[D0042]`.
3. **Read** - `get_document` opens a whole article when a snippet is not enough.
4. **Connect / hop** - the model compares evidence for each entity and launches follow-up
   searches using names and facts it just discovered (e.g. a shared person, event or date).
5. **Record** - `record_finding(claim, doc_ids)` stores verified facts in a notebook. Ids are
   validated, so the agent cannot "record" a source that does not exist.
6. **Answer** - after `review_findings`, it writes: *Answer / Evidence with citations / Gaps*.

The loop is a LangGraph `StateGraph` with two nodes (`agent`, `tools`) and a conditional edge:
if the last message has tool calls, run them and return to the agent; otherwise finish. A step
limit (`MAX_AGENT_STEPS`, default 12 rounds) prevents endless loops.

### Grounding and honesty
* The prompt forbids outside knowledge; every claim needs a `[Dxxxx]` citation.
* The CLI resolves citations to title / publisher / date / URL and **warns if an answer cites an
  id that was never retrieved**.
* Missing or partial evidence must be reported under *Gaps*, or answered "Insufficient information".
  MultiHop-RAG's `null_query` questions test exactly this and are included in `evaluate.py`.

## Project layout

```
Task-2/
  main.py                 CLI (live tool-call trace + reference table)
  run_samples.py          generates sample_outputs.md from real dataset questions
  evaluate.py             accuracy / evidence-recall benchmark
  investigator/
    config.py             paths, model names, chunking, step limit
    ingest.py             download -> chunk -> embed -> FAISS
    tools.py              the 5 agent tools + citation resolver
    agent.py              system prompt + LangGraph loop
```

## Design choices
* **Why both semantic and keyword search?** Embeddings find topics but can miss a specific name;
  exact matching finds every mention of an entity. Multi-hop questions need both.
* **Why a notebook tool?** It forces the agent to separate "what I verified" from "what I think",
  and gives a validated list of sources for the final answer.
* **Chunks carry title + publisher + date** so metadata questions ("which publisher...", "before/after...")
  are answerable and the publisher filter works.
* **Local embeddings** so only the LLM needs an API key.

# Sample queries and outputs

## 1. inference_query

**Question:** Which company, recently involved in an antitrust battle where it provided extensive evidence against claims of hiding discovery items, is the same entity that spent billions to be the default search engine and has faced allegations of both releasing only a "lite" version of an AI model and harming news publishers' revenues, as reported by TechCrunch?

**Tool calls:**

- `search_documents(source='TechCrunch', query='antitrust search engine default AI model news publishers revenues')`
- `search_documents(query='default search engine billions discovery items antitrust AI model lite', source='TechCrunch')`
- `keyword_search(term='discovery')`
- `record_finding(confidence='high', claim='Google is the entity that spent billions ($26.3 billion in 2021) to be the default search engine across platforms.', evidence_doc_ids=['D0238', 'D0016'])`
- `record_finding(confidence='high', evidence_doc_ids=['D0034'], claim="Google has faced antitrust lawsuits and allegations regarding its impact on news publishers' traffic and ad revenue, including through AI features like SGE and Bard.")`
- `review_findings()`

**Agent answer:**

**Answer:**
The company is Google (and its parent company Alphabet) [D0034].

**Evidence:**
- Google spent $26.3 billion in 2021 to make itself the default search engine across various platforms and browsers [D0238, D0016].
- Google has been the subject of major antitrust litigation (such as DOJ and class-action lawsuits) and has faced allegations from news publishers regarding how its AI search features and other tools harm their website traffic and ad revenues [D0034].

**Gaps / uncertainty:**
- The specific details regarding claims of "hiding discovery items" and releasing only a "lite" version of an AI model were not explicitly verified within the retrieved documents.

**Dataset ground truth:** Google

**References:**

- [D0034] News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line - TechCrunch, 2023-12-15T17:56:02+00:00 - https://techcrunch.com/2023/12/15/news-publisher-files-class-action-antitrust-suit-against-google-citing-ais-harms-to-their-bottom-line/
- [D0238] 5 things we learned so far about the Google antitrust case - TechCrunch, 2023-10-31T02:30:32+00:00 - https://techcrunch.com/2023/10/30/5-things-we-learned-so-far-about-the-google-antitrust-case/
- [D0016] More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo - TechCrunch, 2023-11-13T14:37:44+00:00 - https://techcrunch.com/2023/11/13/more-from-the-us-v-google-trial-vertical-search-pre-installs-and-the-case-of-firefox-yahoo/

---

## 2. comparison_query

**Question:** Does the TechCrunch article suggest that Flipboard's implementation of the ActivityPub protocol is aimed at changing its platform structure, while The Verge article focuses on the structural elements of posts within the ActivityPub protocol itself?

**Tool calls:**

- `search_documents(query='Flipboard ActivityPub TechCrunch The Verge')`
- `search_documents(source='The Verge', query='Flipboard ActivityPub')`
- `get_document(doc_id='D0509')`
- `get_document(doc_id='D0508')`
- `record_finding(confidence='high', evidence_doc_ids=['D0508'], claim="The TechCrunch article reports that Flipboard's CEO Mike McCue stated they are effectively reworking their whole backend to ActivityPub and tearing down the walls of their walled garden to become a federated social app.")`
- `record_finding(evidence_doc_ids=['D0509'], confidence='high', claim='The Verge article describes the structural elements of posts within the ActivityPub protocol, stating that every post everywhere is made up of a sender, a message, and a URL, with every user having an inbox and an outbox.')`
- `review_findings()`

**Agent answer:**

**Answer:** Yes, the TechCrunch article suggests that Flipboard's implementation of ActivityPub is focused on changing its platform structure (reworking its backend and opening up its walled garden to become a federated app), while The Verge article focuses on the structural elements of posts within the ActivityPub protocol itself (explaining that every post consists of a sender, a message, a URL, and user inboxes/outboxes).

**Evidence:**
- TechCrunch reports Flipboard CEO Mike McCue explaining that they are "effectively reworking [their] whole backend" to ActivityPub and "tearing down the walls around [their] own walled garden" to become a federated social app [D0508].
- The Verge outlines the structure of ActivityPub, noting that "in the world of ActivityPub, every post everywhere is made up of a sender, a message, and a URL" and that "every user has an inbox and an outbox" [D0509].

**Gaps / uncertainty:** None

**Dataset ground truth:** Yes

**References:**

- [D0508] Flipboard becomes a federated app with support for ActivityPub - TechCrunch, 2023-12-18T16:00:49+00:00 - https://techcrunch.com/2023/12/18/flipboard-becomes-a-federated-app-with-support-for-activitypub/
- [D0509] 2023 in social media: the case for the fediverse - The Verge, 2023-12-19T13:00:00+00:00 - https://www.theverge.com/23990974/social-media-2023-fediverse-mastodon-threads-activitypub

---

## 3. temporal_query

**Question:** Between the TechCrunch report on Sam Bankman-Fried published on October 2, 2023, and the Fortune report on Sam Bankman-Fried published on October 4, 2023, was there consistency in the portrayal of Sam Bankman-Fried's involvement in fraudulent activities?

**Tool calls:**

- `search_documents(query='Sam Bankman-Fried TechCrunch October 2 2023', source='TechCrunch')`
- `search_documents(source='Fortune', query='Sam Bankman-Fried Fortune October 4 2023')`
- `get_document(doc_id='D0031', max_chars=1000)`
- `get_document(max_chars=1000, doc_id='D0032')`
- `search_documents(query='TechCrunch Sam Bankman-Fried October 2 2023 trial', source='TechCrunch')`
- `search_documents(source='Fortune', query='Fortune Sam Bankman-Fried October 4 2023 trial')`
- `record_finding(evidence_doc_ids=['D0031'], claim="TechCrunch's October 2, 2023 report described Sam Bankman-Fried as being accused of orchestrating one of the biggest financial frauds in American history regarding the collapse of FTX.", confidence='high')`
- `record_finding(claim="Fortune's October 4, 2023 report detailed the prosecution's opening statements accusing Sam Bankman-Fried of stealing billions in customer funds through lies, alongside the defense's argument that he acted in good faith and did not steal money.", confidence='high', evidence_doc_ids=['D0032'])`
- `review_findings()`

**Agent answer:**

**Answer:** Yes, there was consistency in how both reports portrayed the accusations surrounding Sam Bankman-Fried, as each highlighted the government's stance that he orchestrated a massive financial fraud involving the collapse of FTX, while also acknowledging the legal context of his trial and not-guilty plea/defense.

**Evidence:**
- TechCrunch's October 2, 2023 report described Sam Bankman-Fried as a disgraced entrepreneur accused of orchestrating "one of the biggest financial frauds in American history" in connection with the collapse of FTX, noting he pleaded not guilty to charges of fraud and conspiracy [D0031].
- Fortune's October 4, 2023 report covered the opening statements of his trial, detailing the prosecution's allegations that Bankman-Fried built his empire on lies and stole billions in customer funds, while also reporting the defense's counter-argument that he acted in good faith and did not defraud anyone [D0032].

**Gaps / uncertainty:** None

**Dataset ground truth:** Yes

**References:**

- [D0031] SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run - TechCrunch, 2023-10-02T13:11:07+00:00 - https://techcrunch.com/2023/10/02/sbf-60-minutes/
- [D0032] Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand - Fortune, 2023-10-04T23:32:53+00:00 - https://fortune.com/crypto/2023/10/04/sam-bankman-fried-lawyers-opening-statements-witnesses-marc-antoine-julliard-adam-yedidia-ftx-commodities-trader-developer/

---

## 4. null_query

**Question:** Considering the information from an article in The Economic Times about Dunzo's latest funding round and a piece from Business Standard detailing Dunzo's expansion plans into new cities, which city, starting with the letter 'B', is both a location where Dunzo has recently expanded its services and is also the city where one of its new investors is headquartered?

**Tool calls:**

- `search_documents(query='Dunzo funding round Economic Times', source='The Economic Times')`
- `search_documents(query='Dunzo expansion plans Business Standard', source='Business Standard')`
- `keyword_search(term='Dunzo')`
- `search_documents(query='Dunzo')`
- `search_documents(query='Economic Times Dunzo funding round')`
- `search_documents(query='Business Standard expansion plans')`
- `review_findings()`

**Agent answer:**

**Answer:**
Insufficient information. 

**Evidence:**
- The provided document collection does not contain any articles from *The Economic Times* regarding Dunzo's latest funding round, nor any piece from *Business Standard* detailing Dunzo's expansion plans into new cities [D0050]. (The only mention of Dunzo across all documents is a brief summary of 2023 tech layoffs from TechCrunch mentioning Dunzo's postponed salaries and layoffs in July 2023 [D0050]).

**Gaps / uncertainty:**
- All details concerning Dunzo's funding round, its investors' headquarters, and its city expansion plans as reported by *The Economic Times* and *Business Standard* are missing from the document collection.

**Dataset ground truth:** Insufficient information.

**References:**

- [D0050] A comprehensive list of 2023 tech layoffs - TechCrunch, 2023-09-28T20:04:20+00:00 - https://techcrunch.com/2023/09/28/tech-layoffs-2023-list/

---


## Evaluation

Evaluated with `python evaluate.py` on random samples of MultiHop-RAG questions (Gemini `gemini-3.5-flash-lite`, 609-article index, FAISS + MiniLM).

| Question type | Questions | Accuracy | Evidence recall | Avg. tool calls |
|---|---:|---:|---:|---:|
| Inference | 4 | 1.00 | 0.69 | 8.8 |
| Comparison | 2 | 0.50 | 0.83 | 8.0 |
| Temporal | 2 | 1.00 | 0.83 | 7.5 |
| Null (unanswerable) | 4 | 1.00 | n/a | 5.5 |

**Metrics**
- **Accuracy:** the gold answer appears in the agent's answer. For null questions, the agent must say the information is insufficient.
- **Evidence recall:** the share of the dataset's gold evidence articles that the agent cited. It is not defined for null questions, which have no evidence.
- **Avg. tool calls:** the number of search, read and record calls per question.

**Notes**
- Samples are small (n = 2–4 per type, 12 in total), so these numbers are indicative, not a benchmark.
- Answer matching is string-based, so it can mark correct answers wrong and vice versa.
- Recall is lower than accuracy because the agent can answer correctly after finding only some of the gold articles.
- On all four unanswerable questions the agent replied "Insufficient information" instead of guessing.
## Limitations
* Answer matching in `evaluate.py` is string-based and approximate.
* Quality depends on the LLM's tool-calling ability; very small models loop or skip searches.
* No cross-session memory; each question starts a fresh investigation.
