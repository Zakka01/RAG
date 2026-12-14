import json, time
from src.models.config import MinimalSearchResults
from src.indexing import IndexingPipeline
from src.searching import Searching
from src.searching import DatasetSearching
from src.answering import SingleQueryAnswer
from src.answering import DatasetAnswer
from src.evaluating import Evaluate

from transformers import pipeline as llm_pipeline


class Pipeline:

    def __init__(self):
        self.indexed_data_file_path = "./data/processed/results_indexed_data.json"


    def get_indexed_data(self) -> dict:
        try:
            with open(self.indexed_data_file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"ERROR: Issue while fetching data from '{self.indexed_data_file_path}': {e}")
            exit(1)


    def get_search_results(self, search_results_path: str) -> dict:
        try:
            with open(search_results_path, "r") as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"ERROR: Issue while fetching search results - {e}")


    def load_llm(self) -> None:
        return llm_pipeline(
            "text-generation",
            model="Qwen/Qwen3-0.6B",
            device_map="auto",
        )


    # The RAG pipeline [index, search, answer, evaluate]

    def index(self, max_chunk_size: int = 2000):
        indexing = IndexingPipeline(max_chunk_size)
        indexing.simulate()


    def search(self, query: str, k: int = 5):
        index_data = self.get_indexed_data()
        searching = Searching(index_data, query, k)
        top_docs = searching.simulate()

        return top_docs


    def search_dataset(self, dataset_path: str, k: int, save_directory: str):
        index_data = self.get_indexed_data()
        searching = DatasetSearching(index_data, dataset_path, k, save_directory)
        searching.simulate()


    def answer(self, query: str, k: int = 5):
        llm_pipe = self.load_llm()
        search_results = self.search(query=query, k=k)
        answering = SingleQueryAnswer(k, llm_pipe)
        answering.generate_answer(query, search_results)


    def answer_dataset(self, student_search_results_path: str, save_directory: str):
        
        start = time.perf_counter()
        llm_pipe = self.load_llm()
        print("Model loading:", time.perf_counter() - start)

        start = time.perf_counter()
        results = self.get_search_results(student_search_results_path)
        print("Loading results:", time.perf_counter() - start)

        start = time.perf_counter()
        answering_dataset = DatasetAnswer(
            student_search_results_path,
            results["search_results"],
            results["k"],
            llm_pipe,
            save_directory
        )
        answering_dataset.simulate()
        print("Answering dataset:", time.perf_counter() - start)


    def evaluate(self, student_search_results_path: str, dataset_path: str):
        evaluate = Evaluate(student_search_results_path, dataset_path)
        evaluate.simulate()