import json
import numpy as np
from src.indexing import IndexingPipeline
from src.searching import LexicalSearch, DatasetSearching, SemanticSearch
from src.answering import SingleQueryAnswer
from src.answering import DatasetAnswer
from src.evaluating import Evaluate
from transformers import pipeline as llm_pipeline
from src.helpers import rrf_reranking


class Pipeline:

    def get_indexed_data(self) -> dict:
        try:

            with open("data/processed/indexed_data.json",
                      "r",
                      encoding="utf-8") as f:

                return json.load(f)  # type: ignore[no-any-return]
        except Exception as e:
            print(f"ERROR: Issue while loading indexed data : {e}")
            exit(1)

    def get_semantic_index(  # type: ignore[return]
            self) -> tuple[np.ndarray, list[dict]]:
        try:

            embeddings = np.load("data/processed/embeddings.npy")
            with open("data/processed/metadata.json", "r") as f:
                metadata_map = json.load(f)
            return (embeddings, metadata_map)

        except Exception as e:
            print(f"ERROR: Issue while fetching data results - {e}")

    def get_search_results(  # type: ignore[return]
            self, search_results_path: str) -> dict:
        try:
            with open(search_results_path, "r") as f:
                data: dict = json.load(f)
            return data
        except Exception as e:
            print(f"ERROR: Issue while fetching search results - {e}")

    def load_llm(self) -> llm_pipeline:
        return llm_pipeline(
            "text-generation",
            model="Qwen/Qwen3-0.6B",
            device_map="auto",
        )

    # The RAG pipeline [index, search, answer, evaluate]
    def index(self,
              max_chunk_size: int = 2000,
              semantic: str = "False") -> None:
        semantic = semantic.lower()
        if semantic not in ("false", "true"):
            raise ValueError(f"Invalid parameter '{semantic}'.\
                             Choose 'False' or 'True'.")

        indexing = IndexingPipeline(max_chunk_size, semantic)
        indexing.simulate()

    def search(self,
               query: str,
               k: int = 5,
               hybrid: str = "False") -> list[dict]:
        hybrid = hybrid.lower()
        k = int(k)
        if hybrid not in ("false", "true"):
            raise ValueError(f"Invalid parameter '{hybrid}'.\
                             Choose 'False' or 'True'.")

        # Lexical mandatory search strategy
        index_data = self.get_indexed_data()
        lexical_search = LexicalSearch(index_data, query, k)
        top_lexical_docs = lexical_search.simulate()

        # Semantic Bonus search strategy
        if hybrid == "true":
            embeddings, metadata_map = self.get_semantic_index()
            semantic_search = SemanticSearch(embeddings,
                                             metadata_map,
                                             query,
                                             k)

            top_semantic_docs = semantic_search.simulate()
            reranked_docs = rrf_reranking(top_lexical_docs, top_semantic_docs)
            return reranked_docs[:k]

        return top_lexical_docs

    def search_dataset(self,
                       dataset_path: str,
                       k: int,
                       save_directory: str,
                       hybrid: str = "False") -> None:

        hybrid = hybrid.lower()
        if hybrid not in ("false", "true"):
            raise ValueError(f"Invalid parameter '{hybrid}'.\
                             Choose 'False' or 'True'.")

        if not isinstance(save_directory, str):
            raise ValueError("save_directory must be a string.")

        save_path = "data/output/search_results/UnansweredQuestions"
        if not save_directory.startswith(save_path):
            raise ValueError(
                f"save_directory must be inside {save_path}"
            )

        index_data = self.get_indexed_data()
        searching = DatasetSearching(index_data, dataset_path,
                                     k, save_directory, hybrid)
        searching.simulate()

    def answer(self, query: str, k: int = 5) -> str:
        search_results = self.search(query=query, k=k)
        llm = self.load_llm()
        answering = SingleQueryAnswer(k, llm)
        answer = answering.generate_answer(query, search_results)
        return answer

    def answer_dataset(self,
                       student_search_results_path: str,
                       save_directory: str) -> None:

        llm = self.load_llm()
        results = self.get_search_results(student_search_results_path)
        answering_dataset = DatasetAnswer(
            student_search_results_path,
            results["search_results"],
            results["k"],
            llm,
            save_directory
        )
        answering_dataset.simulate()

    def evaluate(self,
                 student_search_results_path: str,
                 dataset_path: str) -> None:
        evaluate = Evaluate(student_search_results_path, dataset_path)
        evaluate.simulate()
