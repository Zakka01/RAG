import json
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.schemas.schemas import SearchParams, MinimalSource, \
                                MinimalSearchResults, StudentSearchResults, \
                                RagDataset
from src.helpers import tokenize, get_embedding_model, rrf_reranking
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


class LexicalSearch:

    def __init__(self, indexed_data: dict, query: str, top_k: int) -> None:
        self.indexed_data: dict = indexed_data
        self.config: SearchParams = SearchParams(query=query, top_k=top_k)
        self.k1: float = 0.6
        self.b: float = 0.8
        self.documents_scores: list[dict] = []
        self.STOP_WORDS: set[str] = {"the", "a", "an", "is", "are", "to",
                                     "of", "in", "how", "what", "do", "does",
                                     "can", "i", "it", "for", "and", "or",
                                     "with", "which", "why", "when", "where",
                                     "who", "from", "by", "on", "at", "this",
                                     "that", "be", "would", "should", "can",
                                     "use", "using", "also"}

    def term_in_document_score_bm25(
            self,
            tf: float,
            idf: float,
            avgdl: float,
            D: int) -> float | int:

        """
            Score of one term in one document,
            IDF (how rare the term is),
            tf_part (how well this doc matches it)
        """

        k1, b = self.k1, self.b

        length_norm = 1 - b + b * (D / avgdl)
        tf_part = (tf * (k1 + 1)) / (tf + k1 * length_norm)

        return idf * tf_part

    def ranking_documents(self) -> list[dict]:
        self.documents_scores = sorted(self.documents_scores,
                                       key=lambda doc: doc["score"],
                                       reverse=True)

        top_docs = self.documents_scores[:self.config.top_k]
        filtered_top_docs = []

        for doc in top_docs:
            filtered_top_docs.append({
                "file_path": doc["file_path"],
                "first_character_index": doc["first_character_index"],
                "last_character_index": doc["last_character_index"]
            })

        return filtered_top_docs

    def simulate(self) -> list[dict]:

        tokenized_query = [t for t in tokenize(self.config.query)
                           if t not in self.STOP_WORDS]

        # GET certain DATA from index_data to work on
        documents_statics = self.indexed_data.get("documents_statics", [])
        vocabs = self.indexed_data.get("vocab_statics", {})
        global_statics = self.indexed_data.get("global_statics", {})
        avg_docs_length = global_statics.get("avg_docs_length", 0)

        for doc in documents_statics:
            total_doc_score: float = 0
            basename = os.path.basename(doc["metadata"]["file_path"])
            file_name = os.path.splitext(basename)[0]
            file_terms = set(tokenize(file_name))
            heading_terms = set(doc.get("heading_terms", []))

            for query_term in set(tokenized_query):
                term_frequency = doc["TF_each_word"].get(query_term, 0)
                idf = vocabs.get(query_term, {}).get("idf", 0)

                boost = 1.0
                if query_term in file_terms:
                    boost *= 1.5
                if query_term in heading_terms:
                    boost *= 1.2

                total_doc_score += boost * self.term_in_document_score_bm25(
                    term_frequency,
                    idf,
                    avg_docs_length,
                    doc["document_length"])

            metadata = doc["metadata"]
            self.documents_scores.append({
                "file_path": doc["metadata"]["file_path"],
                "document": doc["document"],
                "first_character_index": metadata["first_character_index"],
                "last_character_index": metadata["last_character_index"],
                "score": total_doc_score
            })

        top_docs = self.ranking_documents()
        return top_docs


class SemanticSearch:

    def __init__(self, docs_embeddings: list,
                 metadata_map: list[dict],
                 query: str, k: int) -> None:
        self.docs_embeddings: list = docs_embeddings
        self.metadata_map: list[dict] = metadata_map
        self.config: SearchParams = SearchParams(query=query, top_k=k)
        self.model: SentenceTransformer = get_embedding_model()

    def ranking_documents(self, docs: list[dict]) -> list[dict]:
        docs = sorted(docs, key=lambda doc: doc["score"], reverse=True)
        top_docs = docs[:self.config.top_k]
        filtered_top_docs = []

        for doc in top_docs:
            filtered_top_docs.append({
                "file_path": doc["file_path"],
                "first_character_index": doc["first_character_index"],
                "last_character_index": doc["last_character_index"]
            })

        return filtered_top_docs

    def simulate(self) -> list[dict]:
        total_docs = []
        query_vec = self.model.encode(
            self.config.query,
            show_progress_bar=False
        )
        scores = cosine_similarity([query_vec], self.docs_embeddings)[0]

        for i, score in enumerate(scores):
            metadata = self.metadata_map[i]
            total_docs.append({
                "file_path": metadata["file_path"],
                "first_character_index": metadata["first_character_index"],
                "last_character_index": metadata["last_character_index"],
                "score": float(score)
            })

        top_docs = self.ranking_documents(total_docs)
        return top_docs


class DatasetSearching:

    def __init__(self,
                 indexed_data: dict,
                 dataset_path: str,
                 top_k: int,
                 save_directory: str,
                 hybrid: str) -> None:

        self.indexed_data: dict = indexed_data
        self.dataset_path: str = dataset_path
        self.top_k: int = int(top_k)
        self.save_directory: str = save_directory
        self.hybrid: str = hybrid

    def load_dataset(self) -> dict:
        try:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                dataset: dict = json.load(f)
        except Exception as e:
            print(f"ERROR: Issue while fetching data from \
                  '{self.dataset_path}': {e}")
            exit(1)

        return dataset

    def get_semantic_index(  # type: ignore[return]
            self) -> tuple[np.ndarray, list[dict]]:
        try:

            embeddings = np.load("data/processed/embeddings.npy")
            with open("data/processed/metadata.json", "r") as f:
                metadata_map = json.load(f)
            return (embeddings, metadata_map)

        except Exception as e:
            print(f"ERROR: Issue while fetching data results - {e}")

    def save_results(self, final: dict) -> None:
        os.makedirs(self.save_directory, exist_ok=True)
        file_name = os.path.basename(self.dataset_path)
        file_path = os.path.join(self.save_directory, file_name)

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(final, f, indent=2)
        print(f"Result Saved to {file_path}")

    def simulate(self) -> None:
        try:
            self.documents_scores: list[dict] = []
            # prevent loading the semantic indexed data inside the dataset loop
            if self.hybrid == "true":
                embeddings, metadata_map = self.get_semantic_index()

            dataset = self.load_dataset()
            rag_questions = dataset["rag_questions"]

            valid_dataset = RagDataset(rag_questions=rag_questions)
            dataset_search_results = []

            for query in tqdm(valid_dataset.rag_questions):
                question_id = query.question_id
                question = query.question

                lexical_search = LexicalSearch(self.indexed_data,
                                               question,
                                               self.top_k)
                lexical_top_docs = lexical_search.simulate()
                top_docs = lexical_top_docs

                # if hybrid search, apply semantic search and RRF
                if self.hybrid == "true":
                    semantic_search = SemanticSearch(embeddings, metadata_map,
                                                     question, self.top_k)
                    semantic_top_docs = semantic_search.simulate()
                    reranked_docs = rrf_reranking(lexical_top_docs,
                                                  semantic_top_docs)
                    top_docs = reranked_docs[:self.top_k]

                retrieved_srcs = []
                for doc in top_docs:
                    valid_doc = MinimalSource(
                        file_path=doc["file_path"],
                        first_character_index=doc["first_character_index"],
                        last_character_index=doc["last_character_index"]
                    )
                    retrieved_srcs.append(valid_doc)

                valid_search_results = MinimalSearchResults(
                    question_id=question_id,
                    question=question,
                    retrieved_sources=retrieved_srcs
                )
                dataset_search_results.append(valid_search_results)

            student_search_results = StudentSearchResults(
                search_results=dataset_search_results,
                k=self.top_k
            )

            final = student_search_results.model_dump()
            self.save_results(final)

        except Exception as err:
            print(f"ERROR: {err}")
