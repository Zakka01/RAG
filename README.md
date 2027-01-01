*This project has been created as part of the 42 curriculum by zahrabar.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the **vLLM 0.10.1** codebase. It indexes the `.py` and `.md` files, retrieves the most relevant chunks for a question, and passes them to a local LLM (`Qwen/Qwen3-0.6B`), which writes a short answer grounded in those chunks. Retrieval quality is measured with recall@k against ground-truth datasets.



## Instructions

**Requirements:** Python ≥ 3.10, [`uv`](https://docs.astral.sh/uv/), and the vLLM source tree in `data/raw/vllm-0.10.1/`.

```bash
make install               # install dependencies
make run ARGS="<command>"  # same as: uv run python -m src <command>
make lint                  # flake8 + mypy
make clean                 # remove caches, indices and outputs
```

| Command          | Main options |
|------------------|--------------|
| `index`          | `--max_chunk_size` (≤ 2000), `--semantic True/False` |
| `search`         | `--query`, `--k`, `--hybrid True/False` |
| `search_dataset` | `--dataset_path`, `--k`, `--save_directory`, `--hybrid True/False` |
| `answer`         | `--query`, `--k` |
| `answer_dataset` | `--student_search_results_path`, `--save_directory` |
| `evaluate`       | `--student_search_results_path`, `--dataset_path` |

API: `uv run uvicorn src.api:app` exposes `GET /health`, `POST /search` and `POST /answer`.



## Example usage

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src search --query "How is the KV cache block size configured?" --k 5
uv run python -m src answer --query "What is the default gpu_memory_utilization?" --k 5

uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
    --k 10 --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --save_directory data/output/answers

uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```



### 42 Network – Goinfre setup (optional)

On 42 machines, the home directory has a small storage quota, and the dependencies (PyTorch) and models (Qwen3-0.6B, MiniLM) can exceed it. For evaluation, run:

```bash
make setup-goinfre
```

This installs the dependencies with the virtual environment, the `uv` cache, the Python install and the Hugging Face cache all under `/goinfre/$USER/rag-against-the-machine`, so the home-directory quota stays free.



## System architecture

The pipeline has four stages, coordinated by `src/pipeline.py`:

1. **Indexing** (`src/indexing.py`): walks the source tree, splits files into chunks, computes BM25 statistics, and saves them to `data/processed/indexed_data.json`. With `--semantic True`, it also saves MiniLM embeddings (`embeddings.npy`, `metadata.json`).
2. **Search** (`src/searching.py`): scores every chunk against the query with BM25 and returns the top-k spans (`file_path`, `first_character_index`, `last_character_index`). In hybrid mode, it also runs cosine-similarity search and merges the two rankings.
3. **Answer** (`src/answering.py`): reads the text of the retrieved spans from disk, builds a prompt, and generates an answer with Qwen3-0.6B.
4. **Evaluate** (`src/evaluating.py`): compares the retrieved spans with the ground-truth sources and computes recall@1/3/5/10.

Shared helpers (tokenizer, embedding model, RRF) are in `src/helpers.py`. Pydantic schemas are in `src/schemas/schemas.py`. The CLI is `src/__main__.py` (built with `fire`), and the API is `src/api.py` (FastAPI).



## Chunking strategy

- `.py` files use LangChain's `PythonCodeTextSplitter`, which splits on `class` and `def` boundaries first.
- `.md` files use `MarkdownTextSplitter`, which splits on headings first.
- Chunk size is at most 2000 characters, with a 200-character overlap.
- Each chunk stores its exact character offsets in its source file, so search results are spans rather than copied text.
- The vLLM tree produces about 14,500 chunks.



## Retrieval method

- **Tokenization:** a code-aware tokenizer keeps each full identifier and also splits it on `.`, `_` and CamelCase. For example, `CacheConfig` gives `cacheconfig`, `cache` and `config`. Python `import` lines are dropped, and file-name tokens are added to every chunk from that file.
- **Ranking:** BM25 with `k1 = 0.6` and `b = 0.8`. Stop words are removed from the query. A term's score is boosted ×1.5 if it appears in the file name and ×1.2 if it appears in a Markdown heading.
- **Hybrid (optional):** `all-MiniLM-L6-v2` cosine similarity, fused with the BM25 ranking by Reciprocal Rank Fusion: `Σ 1 / (60 + rank)`.



## Performance analysis

A retrieved span counts as a hit if it is in the same file as a ground-truth source and their character overlap has IoU ≥ 0.05. The scores below are mean recall on the public datasets (chunk size 2000):

| Dataset | Mode   | R@1   | R@3   | R@5   | R@10  |
|---------|--------|-------|-------|-------|-------|
| code    | BM25   | 0.515 | 0.717 | 0.828 | 0.889 |
| code    | Hybrid | 0.404 | 0.667 | 0.737 | 0.859 |
| docs    | BM25   | 0.610 | 0.810 | 0.860 | 0.890 |
| docs    | Hybrid | 0.520 | 0.730 | 0.820 | 0.890 |

BM25 performs best. Questions about code usually contain exact identifiers, and a general-purpose embedding model adds noise rather than useful matches. Lexical indexing takes about 10 s, and lexical + semantic indexing about 1 min (Apple Silicon, CPU).



## Design decisions

- BM25 is implemented from scratch, which gives full control over tokenization and boosting. All statistics are precomputed at index time.
- Search returns spans instead of copied text. The output files stay small, and the LLM sees exactly the original source.
- Pydantic validates all dataset, search and answer files.
- The LLM is small and local, with greedy decoding for reproducible answers. A strict prompt tells it to use only the provided excerpts and to answer "I don't know" otherwise.



## Challenges faced

- **Code identifiers broke standard tokenization.** Fixed with the custom identifier, snake_case and CamelCase tokenizer.
- **`import` lines matched too many queries.** They are stripped before indexing.
- **Questions name modules that don't appear in the chunk text.** Fixed by adding file-name tokens and a file-name boost.
- **Long boilerplate chunks ranked too high.** Fixed by tuning `k1` and `b`.
- **Definitions were split across chunks.** Fixed by using language-aware splitters with overlap.
- **The LLM hallucinated answers.** Reduced with a strict system prompt, labeled sources and greedy decoding.



## Resources


- RAG - A Deep Dive: https://newsletter.systemdesign.one/p/how-rag-works
- LangChain text splitters: https://reference.langchain.com/python/langchain-text-splitters/langchain_text_splitters
- Sentence-Transformers: https://huggingface.co/sentence-transformers
- FastAPI: https://fastapi.tiangolo.com/

**AI usage:** AI was used to explain concepts (BM25, RRF, IoU matching), to help debug errors, to help write the regexes.
