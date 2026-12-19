# Structure RAG

Ask an English question about a PDF (searchable or scanned) or Markdown file. The project finds the document's sections, indexes them in Qdrant, retrieves by meaning and keywords, reranks the fused results, and answers with a quoted passage, its heading path, and its PDF page. The supplied 11-page QCNN paper is included, so you can run the same example and tests without downloading a different document.

Everything runs on your laptop. No GPU, account, paid API, or deployment is required. Internet is needed for initial package and model downloads. Use English for this version; the retrieval models are English-oriented. For an Ubuntu laptop, Python 3.10–3.12 and 4 GB of free RAM are a practical starting point, not a tested minimum. Leave a few GB of free disk for Python, the Ollama installation, and model files. The default Ollama model itself is about 1 GB.

## From Ubuntu to the first answer

Run the commands in the extracted `structure-rag` folder, the one containing this README. On a fresh Ubuntu machine, install the basic packages first:

```bash
sudo apt update
sudo apt install -y python3 python3-venv curl ca-certificates zstd
python3 --version
```

**OCR for scanned PDFs (optional, same step):** one more package gives you Tesseract and its English language data. Without it everything still works on PDFs that have a text layer; scanned pages are skipped with a notice that prints this exact command.

```bash
sudo apt install -y tesseract-ocr tesseract-ocr-eng
```

Other languages need their own package, for example `tesseract-ocr-fra`, and `RAG_OCR_LANG=eng+fra` in `.env`. `bash check.sh` prints a `PASS OCR` or `WARN OCR` line telling you which case you are in.

### Fast path: one command in the project folder

If Ollama is already installed:

```bash
bash quickstart.sh
```

If it is not installed, this opt-in command runs the [official Ollama installer](https://docs.ollama.com/linux), which may prompt for `sudo`, and then runs the same quickstart:

```bash
bash quickstart.sh --install-ollama
```

The script creates `.venv`, installs Python dependencies, copies `.env.example` to `.env` if needed, starts a temporary loopback Ollama if one is not already listening, pulls the model if missing, fetches the ONNX weights, builds the embedded Qdrant index, runs `check.sh`, and checks the first answer. The expected result is a passage about **Pauli-Z**, from **PDF page 5**, under **3 > 3.2 > 3.2.1**. The temporary Ollama process, if started by this script, stops when the script exits. For more questions later, start Ollama again using Step 3. The script leaves your index and model files intact.

If you want to see or control each step, use the instructions below instead. Pick **one** Qdrant route. The fast path uses the embedded route.

### 1. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

`.env` is read from the project folder. Exported variables with the same names win. It is a configuration file, not a shell script. You do not need to source it.

### 2. Choose where Qdrant runs

**A. Embedded Qdrant, recommended for this paper and the simplest laptop setup.** No Docker and no installation outside the Python requirements. Leave `RAG_QDRANT_URL` empty in `.env`. When you index the paper it creates `.data/cmis-paper.qdrant`, a Qdrant local database backed by on-disk storage. It is not a hand-written JSON vector list. The application opens and closes it on demand; there is no port to start. Run only one process against the same embedded path at a time.

**B. Qdrant server with Docker.** Skip the install commands if Docker is already available. The `127.0.0.1` port binding keeps Qdrant off your LAN; the named Docker volume keeps the index when the container stops.

```bash
sudo apt install -y docker.io
sudo systemctl enable --now docker
sudo docker run -d --name structure-rag-qdrant \
  -p 127.0.0.1:6333:6333 \
  -e QDRANT__TELEMETRY_DISABLED=true \
  -v structure-rag-qdrant-data:/qdrant/storage \
  qdrant/qdrant:v1.20.4
curl -fsS http://127.0.0.1:6333/readyz
```

If you already created that container, use `sudo docker start structure-rag-qdrant` instead of `docker run`. If port 6333 is occupied, map a different host port (for example `127.0.0.1:16333:6333`) and set that same port in the URL below. The Docker registry tag was checked; the Docker commands were not run here.

**C. Qdrant server without Docker.** Run these steps in a separate terminal, starting from the project folder. The official static Linux binary avoids the newer glibc requirement of the GNU build. The command selects AMD64 (`x86_64`) or ARM64 (`aarch64`) by CPU and checks the release archive. Only AMD64 was executed here.

```bash
mkdir -p .data/qdrant-server
cd .data/qdrant-server
case "$(uname -m)" in
  x86_64) arch=x86_64; sum=fedecfafd69993441912f779323b8a016145c05ec00feafc13ca71984c09fe38 ;;
  aarch64) arch=aarch64; sum=71d8fd04eba1f55410dd2a2445f68a52c65af2df50869c009d61d08c436d92ae ;;
  *) echo 'Qdrant release not covered for this CPU. Use embedded Qdrant.'; exit 1 ;;
esac
curl -fL "https://github.com/qdrant/qdrant/releases/download/v1.20.4/qdrant-${arch}-unknown-linux-musl.tar.gz" -o qdrant.tgz
printf '%s  qdrant.tgz\n' "$sum" | sha256sum -c - && tar -xzf qdrant.tgz
cat > qdrant.yaml <<'YAML'
telemetry_disabled: true
service:
  host: 127.0.0.1
  http_port: 6333
  grpc_port: 6334
storage:
  storage_path: ./storage
YAML
./qdrant --version
./qdrant --config-path qdrant.yaml
```

Keep the server terminal open. From your project terminal, if using **B or C**, verify and configure it:

```bash
curl -fsS http://127.0.0.1:6333/readyz
sed -i 's|^RAG_QDRANT_URL=.*|RAG_QDRANT_URL=http://127.0.0.1:6333|' .env
```

Use `RAG_COLLECTION` in `.env` to choose the server collection name. The default is `book_sections`. Choose a new name for another document. If the server at that address isn't yours, don't index into it. For embedded, leave `RAG_QDRANT_URL=` and choose a new `RAG_DB` directory for a different file. This project will not overwrite an existing index or collection.

### 3. Install and start Ollama

If `ollama --version` is missing, the official Linux install command is:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Check in your project terminal:

```bash
curl -fsS http://127.0.0.1:11434/api/tags
```

If the install started the service, skip starting a second copy. If nothing is listening, run this in another terminal and keep it open:

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

Then pull the free local 1.5B model into Ollama's own model cache, and check the exact tag:

```bash
OLLAMA_HOST=127.0.0.1:11434 ollama pull qwen2.5:1.5b
OLLAMA_HOST=127.0.0.1:11434 ollama list
```

The application asks Ollama to run with `num_gpu=0`. It accepts only loopback URLs and rejects cloud model tags. For a persistent modern Ollama service, see [Ollama's local-only settings](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) to disable cloud in the service as well. No cloud login is needed.

### 4. Download the local retrieval models and build the index

Back in the project terminal and with the venv active:

```bash
python -m ragbook fetch-models
python -m ragbook sections fixture/cmis-2023-paper15.pdf
python -m ragbook index fixture/cmis-2023-paper15.pdf
```

`fetch-models` (which Quickstart calls automatically) downloads a pinned BGE-small-en-v1.5 embedding model to `.models/embed/` and an MS MARCO MiniLM-L-6-v2 cross-encoder to `.models/rank/`. These are quantized ONNX weights; all four files are SHA-256 checked. They total about 56 MB. Subsequent queries load these cached files locally. `RAG_MODELS` controls the directory. For the source paper, the expected index count is **14 structural sections**.

### 5. Check the setup and ask the first question

```bash
bash check.sh --expect fixture/cmis-2023-paper15.pdf
python -m ragbook ask 'Which operator measures each qubit on the computational basis?'
```

| Check line | What PASS means |
|---|---|
| Qdrant | The embedded engine starts or the selected local server responds. |
| Ollama | The loopback Ollama endpoint responded. |
| Ollama model | The configured model tag is installed. Generation is tested by `ask`. |
| Embedding model | The local BGE files passed checksums and produced a 384-dimensional vector. |
| Cross-encoder | The local MiniLM files passed checksums and scored a real question/passage pair. |
| Index | The collection opens, metadata matches, and it has sections. `--expect` also checks the indexed file's SHA-256. |

The script exits nonzero if any line fails and prints a fix next to the line. If Ollama is down, `ask` returns a short `ollama serve` error instead of a stack trace. If everything passes but the answer is not on-topic, inspect `--debug` and compare `--no-rerank`. The quoted passage is evidence, not a guarantee that it answers the question.

### Use your own PDF or Markdown

This example creates a separate embedded index so the paper index stays intact. Replace `my-book.pdf` with your own file path; no Python code edits.

```bash
python -m ragbook sections 'my-book.pdf'
python -m ragbook index 'my-book.pdf' --qdrant-url '' --db .data/my-book.qdrant
bash check.sh --qdrant-url '' --db .data/my-book.qdrant --expect 'my-book.pdf'
python -m ragbook ask 'What does the first chapter explain?' --qdrant-url '' --db .data/my-book.qdrant --debug
```

The same commands accept `.md` or `.markdown`. Markdown has heading breadcrumbs but no PDF pages. For a Qdrant server use a different `--collection` instead of a different `--db`. Scanned pages are OCR'd automatically (see OCR below). `sections` helps you catch a poor heading parse before building the index.

## Architecture

```text
INDEX
PDF / Markdown -> document-native heading detection -> section tree
                         |
        heading + its body + parent ID + breadcrumb + page map
                         |
         LangChain Documents + local BGE -> persistent Qdrant

QUERY (LangGraph)
 route / validate
    |  \ invalid -> clear error
    +--> dense LangChain retriever -> Qdrant cosine
    +--> sparse LangChain retriever -> BM25 over Qdrant's saved text
              |                         |
              +--------- join ----------+
                           |
             reciprocal rank fusion (RRF)
                           |
             local MiniLM section reranking
                           |
             short passages from top 3 sections
                           |
             LangChain prompt -> local Ollama selects a quote
                           |
             verify selection, source, page and literal span
              |             |                    |
            answer       retry once        clear abstention/error
```

The chunk is a heading and its own body up to the next heading. A child gets its own section record with its parent's ID and the whole breadcrumb. The PDF parser combines numbered levels, type size/weight and matching bookmarks. It handles split title lines, page continuations and common running headers. Markdown uses ATX and Setext headings. Long sections are split into temporary scoring windows to stay within the model's token limit. These are not separate indexed chunks and don't change citations. Each section has one dense vector. BM25 starts from Qdrant's stored payload, not an independent text or vector file that can drift from it.

Dense and sparse retrieval are separate graph branches. RRF sums `1/(60 + rank)` from each list. After fusing the top eight candidates, the cross-encoder scores each question/section pair (max across that section's scoring windows). `--no-rerank` preserves RRF order. Both modes use the same within-section passage scorer for a fair comparison. Ollama then chooses a passage ID. The program emits the matching source span, not unverified text generated by the model. The verifier checks that the ID and exact normalized text match a retrieved section and its cited page. An invalid ID or payload retries once; a no-answer decision returns an abstention. An available quote can still be beside the point. The verifier is **not** a general relevance, entailment, or factuality checker.

## Tests and measured results

```bash
# Uses your local weights; no Ollama needed for the default test run.
python -m pytest -q

# Same real-PDF integration test with real local Ollama instead of a test selector.
RAG_TEST_OLLAMA_URL=http://127.0.0.1:11434 python -m pytest -q -m integration

# Re-run the paired 20-question benchmark on the embedded paper index.
python -m eval.run --db .data/cmis-paper.qdrant --models .models --out eval/my-run.json
```

The benchmark uses the submitted paper, matched byte-for-byte against the published copy. Each arm asks the same 20 questions, gives exactly three sections to the same evidence picker, and uses the same Qwen 2.5 1.5B model. Only the ranking of the fused sections changes. *Hit@k* means a gold section and a relevant page are present in the first `k` results. *Answer correct* means the selected quote contains the hand-written expected facts and cites an accepted section and page. This is a small, single-document check, not a representative benchmark. See [the question and grading file](eval/questions.json) and [the full result](eval/results.json), including quotes, pages and failed questions.

| Metric (20 questions) | RRF order | With section reranker |
|---|---:|---:|
| Section hit@1 | 16/20 (80%) | 18/20 (90%) |
| Section hit@3 | 20/20 (100%) | 20/20 (100%) |
| Correct cited answers | 15/20 (75%) | 14/20 (70%) |
| Median section reranking time | n/a | 688 ms |
| Median graph query time, including local generation | 7.36 s | 7.43 s |

Reranking put a relevant section first more often but didn't improve end-to-end answer quality. For example, the reranked answer to the related-work question quoted the proposed model's dataset list instead of identifying Inception-v3. Both modes found the pre-processing section but omitted the `0–1` range when asked for it. Good retrieval does not fix a weak final passage selection. The last-mile quote selection is the next thing to improve before claiming higher answer accuracy. For this paper, use `--no-rerank` to compare that baseline directly.

### What was actually run

- Linux x86-64, CPU only, Python 3.10: fresh venv dependency install, pinned model download from an empty directory, embedded Qdrant database build from the exact paper and local ONNX inference.
- The full test suite: 17 passing tests, including real PDF extraction, persisted Qdrant reopen, local ONNX models, and graph routing and retry tests. The PDF integration test was also run with real Ollama. Full paired evaluation used real Ollama 0.1.48 with `qwen2.5:1.5b`; install current Ollama from the official instructions rather than downgrading to that test version.
- Qdrant v1.20.4 AMD64 static binary started and indexed the paper using the HTTP server route. Quickstart was exercised with no project venv, model files, or vector index and an already installed Ollama binary with the public model in its cache. Model pulling was separately exercised from Ollama.
- Not executed: Ubuntu `apt` changes, Ollama's system-wide installer, Docker run commands, ARM downloads/execution, or the user's laptop itself.

## OCR for scanned pages

The default parser checks every PDF page. A page with fewer than 20 letters or digits in its text layer is OCR'd with Tesseract (CPU, 300 dpi, local). A page that has text is never OCR'd; a mixed PDF only pays for its scanned pages. OCR'd pages keep their physical PDF page number, and headings in OCR text go through the same heading rules, so breadcrumbs and the section tree look the same as for a text PDF. A cited section lists `ocr_pages` when its text was read by OCR.

If Tesseract or the language data is missing, the project does not crash: text pages are indexed, skipped scan pages are listed on stderr with the install command (`sudo apt install -y tesseract-ocr tesseract-ocr-eng`), and a PDF with no usable text at all fails with that same command.

Because OCR has no font weight and noisy type sizes, `ragbook/ingest/ocr.py` rebuilds the cues the heading rules need: it joins a section number to its title when Tesseract splits them, drops chart and equation debris, recognises numbered lines and standard headings (Abstract, References and so on) as headings, and treats large type at the top of a page as the title. This is tuned on one paper. Headings that are neither numbered nor standard can be missed.

Measured here (CPU, 2 cores): OCR costs about 3.2 s per page (11 pages indexed in 35 s). The paper rendered to an image-only PDF indexed to the same 14 sections as the text PDF. Retrieval-only check (no LLM, `python -m eval.retrieval_only <db>`, the 20 questions): text PDF hit@1 16/18 (RRF/reranked), hit@3 20/20. Scanned copy hit@1 18/19, hit@3 20/20. The scan scoring slightly higher is noise from one small paper, not a claim that OCR is better.

## Optional Docling parser

Pick it with `--parser docling` (CLI), `parser=docling` (API) or the Docling option in the UI. It uses Docling's layout analysis and `HybridChunker`; chunks are grouped under their heading path into the same section tree. It is **not** in `requirements.txt`. Install it only if you want it: `pip install -r requirements-docling.txt`. Expect a large download (it pulls PyTorch and layout models, typically several GB of disk), more RAM than the default parser (plan for 8 GB or more) and much slower parsing than the default parser. If it is missing the option is disabled and shows that command; nothing else changes.

**Not verified:** Docling was never installed in the environment where this was built (a 2 GB RAM box), so the Docling adapter has only been tested for its not-installed behaviour. It is written against Docling's documented `DocumentConverter` and `HybridChunker` API. There is no Docling vs default comparison on the 20 questions.

## API and browser UI

```bash
python -m ragbook serve --port 8000     # loopback only, http://127.0.0.1:8000/
```

The UI at `/` is plain HTML, CSS and JavaScript with three themes (Instrument, Blueprint, Paper; the choice is remembered). It only calls the API below. Interactive docs are at `/docs`. The CLI, API and UI all call `ragbook/pipeline.py`.

| Endpoint | What it does |
|---|---|
| `GET /health` | Qdrant, models, Ollama, OCR and Docling, each with `ok`, `detail` and a `fix` command when not ok |
| `GET /options` | Parsers and features available, with an `install_hint` for each unavailable one |
| `GET /indexes` | Indexes built through the API |
| `POST /index` | Multipart: `file` (PDF) or `bundled=true`, `name`, `parser` (`default`/`docling`), `chunking` (`structure`), `replace` |
| `POST /ask` | JSON: `question`, `index`, `rerank`. Returns answer, citations (quote, page, section path), ranked candidates, timings |

```bash
curl -s localhost:8000/health
curl -s localhost:8000/options
curl -s -F bundled=true -F name=paper localhost:8000/index
curl -s -F file=@my-scan.pdf -F name=scan -F parser=default localhost:8000/index
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"Which operator measures each qubit on the computational basis?","index":"paper","rerank":true}'
```

Errors are JSON `{"error": ..., "fix": ...}` with 404 (unknown index), 409 (index exists, parser not installed), 413 (over 50 MB), 422 (bad input), 503 (Ollama down). The server accepts only loopback `Host` headers and has no authentication; do not expose it. The embedded Qdrant store allows one request at a time (a lock serialises them). Only the `structure` chunking mode exists; the Docling parser has its own hybrid chunker grouped by heading.

## Code layout

| Folder / file | Job |
|---|---|
| `ragbook/core/` | `config.py` (settings from `.env` or environment), `errors.py` |
| `ragbook/ingest/` | Parsers behind one `Parser` interface: `default.py`, `docling.py`, `ocr.py`; `load()` returns section Documents. Add a parser by writing a class and listing it in `PARSERS` |
| `ragbook/chunking.py` | Items (heading or paragraph with page) to the section tree |
| `ragbook/store/` | Qdrant access: open, populate, build, schema check |
| `ragbook/retrieval/` | `search.py` (dense, BM25 sparse, RRF), `encoders.py` (ONNX embedder and cross-encoder reranker) |
| `ragbook/graph.py` | LangGraph state and nodes; no I/O of its own |
| `ragbook/llm/` | `ollama.py` (client, prompt), `verify.py` (evidence selection, quote verifier) |
| `ragbook/pipeline.py` | The one path: `index_file`, `ask`, `health`, `options` |
| `ragbook/api/`, `ragbook/cli.py`, `ragbook/ui/` | FastAPI routes and typed schemas; thin CLI; static front end |
| `eval/`, `tests/` | Evaluation scripts; tests mirror the modules |

Honest gaps in this layout: the BM25 index is built in `retrieval/search.py` from Qdrant's stored payload (not in `store/`), and `graph.py` calls the retrievers and the LLM through objects passed in, which keeps it thin but still calls them. Some functions return plain dicts (`pipeline.ask`, `health`); the API validates them into typed models at the boundary.

## Talking about this project

**Architecture in five lines.** 1) Parse the document into headings and page-tagged paragraphs; OCR the pages that have no text. 2) Store one record per heading section in Qdrant with its breadcrumb and pages. 3) For a question, search by meaning (embeddings) and by keywords (BM25) and merge the lists with reciprocal rank fusion. 4) Rerank the merged sections with a small cross-encoder. 5) A local 1.5B model only picks which passage answers; the program prints that exact quote with its page and section path, or says it could not find one.

**Decisions and why.**
- *Heading-based chunks, not fixed-size windows.* A section is the unit a person cites, so the page and breadcrumb are exact and a quote cannot straddle two topics. Cost: long sections are scored in windows, and a bad heading parse hurts everything downstream (that is why `sections` exists).
- *RRF over one retriever.* Embeddings miss exact terms and BM25 misses paraphrase. RRF needs no score tuning. Measured on this paper: RRF order puts a correct section first for 16 of 20 questions.
- *Cross-encoder reranker.* It moved the right section to first place for 18 of 20 questions (from 16). It adds about 0.7 s on CPU.
- *Quote verifier.* The model returns a passage number, never text. The program checks that the quote exists verbatim in a retrieved section on the cited page, otherwise it abstains. This blocks invented quotes; it does not check that the quote answers the question.
- *Small local model.* Free, private, runs on a laptop CPU. The price is weak passage choice.
- *Docling as optional.* A stronger layout parser would help on complex documents, but it is heavy, so it is opt-in and unmeasured here.

**What did not help (numbers from the stored 20-question run, not re-run after the OCR work).** Reranking improved section hit@1 from 16/20 to 18/20 but correct cited answers went from 15/20 to 14/20. Better retrieval did not fix the last step, where the 1.5B model picks a wrong passage inside the right section.

**Measured results and meaning.** Section hit@3 is 20/20 on one 11-page paper: the right section is almost always retrieved. End-to-end correct answers are 14 to 15 of 20. One document, 20 hand-written questions: it shows the pipeline works, not that it generalises.

**Weakest point and next step.** Passage selection by the small model. Next step: score sentences inside the top section with the cross-encoder and let the model choose only among the top two or three, then re-measure on the same 20 questions, and add a second document with a scan to the question set.

## Two-minute demo

1. `cd structure-rag && bash quickstart.sh` (first run downloads models; later runs take seconds). Expect `Pauli-Z`, PDF page 5.
2. `bash check.sh` and point at the OCR, Ollama and Index lines.
3. `.venv/bin/python -m ragbook serve` and open http://127.0.0.1:8000/ .
4. Click **Build index** with the bundled paper. Ask: *Which operator measures each qubit on the computational basis?* Show page 5, the section path 3 / 3.2 / 3.2.1 and the ranked candidates.
5. Untick the reranker, ask again, compare the candidate order and timing.
6. Choose **Upload a PDF**, pick `fixture/cmis-2023-paper15-scanned.pdf` (the paper as an image-only PDF), **Build index** (about 3 s per page), ask something from it and show the page number and "read by OCR".
7. Point at the greyed Docling option and its install command.

## What was and was not verified

Run here: 43 tests pass (`python -m pytest -q --cov=ragbook`, 85% line coverage overall; per-module numbers in `eval/coverage.txt`); API run end to end with real models and a real upload; OCR on a scanned and a mixed PDF. Not verified: Docling (never installed here); the 20-question end-to-end evaluation was not re-run after these changes because Ollama was killed for memory on the 2 GB build machine, so the numbers in "Tests and measured results" are the earlier ones. Retrieval-only numbers above were re-run. The exact-quote check and generation were exercised through the API with a stubbed selector in tests and with real Ollama only in some single-question runs (`qwen2.5:1.5b` answered Pauli-Z, page 5, on the scanned paper; later requests on the small machine were killed).

## Production scope

This is a production-shaped local baseline, not a multi-user service. It has explicit storage, source-aware ingestion, pinned retrieval weights, bounded model prompts, answer provenance, a fail-closed quote check, deterministic fusion, a read-only health check, repeatable tests and saved evaluation results. It hasn't been load-tested against large collections or diverse books. Flat local BM25, embedded Qdrant and per-command model init are designed for a laptop or prototype, not high concurrency. OCR quality varies with scan quality; tables, columns, equations, complex reading order and footnotes aren't reliable enough for exact structured extraction, and they are worse on OCR'd pages than on text pages. The system can return an authentic but irrelevant quote. It does not generate free-form summaries or verify multi-hop inferences. There's no auth, remote/cloud operation, streaming API, backup/restore automation, or service telemetry. In server mode keep Qdrant bound to loopback; it has no auth configured here.

## Fixture and model sources

- Hamza Kamel Ahmed, Baraa Tantawi and Gehad Ismail Sayed, *Multiclass Image Classification Based on Quantum-Inspired Convolutional Neural Network*, CMIS 2023, CEUR Workshop Proceedings. [Published PDF](https://ceur-ws.org/Vol-3392/paper15.pdf), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The PDF included here is unchanged, SHA-256 `82f9f2e2da39af7c0e296d9a5f514eed11ba108d9a028aac5cc9299617d135a5`.
- [BGE-small-en-v1.5 ONNX weights](https://huggingface.co/Xenova/bge-small-en-v1.5), [MS MARCO MiniLM-L-6-v2 ONNX weights](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2), [Qwen2.5 1.5B tag on Ollama](https://ollama.com/library/qwen2.5:1.5b). No weights are included in the ZIP.
- [Qdrant v1.20.4 release](https://github.com/qdrant/qdrant/releases/tag/v1.20.4), [official Docker image](https://hub.docker.com/r/qdrant/qdrant).
