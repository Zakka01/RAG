import json, re, os
from src.models.config import SearchParams,MinimalSource, MinimalSearchResults, StudentSearchResults, RagDataset
from src.helpers import tokenize

class Searching:

    def __init__(self, indexed_data: dict, query: str, top_k: int):
        self.config = SearchParams(query=query, top_k=top_k)
        self.indexed_data = indexed_data

        self.k1 = 1.2
        self.b = 0.75

        self.documents_scores = []

        self.STOP_WORDS = {"the", "a", "an", "is", "are", "to", "of", "in", "how",
              "what", "do", "does", "can", "i", "it", "for", "and", "or", "with"}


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


    def ranking_documents(self):
        self.documents_scores = sorted(self.documents_scores, key=lambda doc: doc["score"], reverse=True)
        top_docs = self.documents_scores[:self.config.top_k]
        filtered_top_docs = []

        for doc in top_docs:
            filtered_top_docs.append({
                "file_path": doc["file_path"],
                "first_character_index": doc["first_character_index"],
                "last_character_index": doc["last_character_index"]
            })

        return filtered_top_docs


    def simulate(self) -> list:

        tokenized_query = [t for t in tokenize(self.config.query)
                            if t not in self.STOP_WORDS]

        # GET certain DATA from index_data to work on 
        documents_statics = self.indexed_data.get("documents_statics", [])
        vocabs = self.indexed_data.get("vocab_statics", {})
        global_statics = self.indexed_data.get("global_statics", {})
        avg_docs_length = global_statics.get("avg_docs_length", 0)

        for doc in documents_statics:
            total_doc_score = 0
            for query_term in set(tokenized_query):
                term_frequency = doc["TF_each_word"].get(query_term, 0)
                idf = vocabs.get(query_term, {}).get("idf", 0)
                total_doc_score += self.term_in_document_score_bm25(term_frequency, idf, avg_docs_length, doc["document_length"])

            self.documents_scores.append({
                "file_path": doc["metadata"]["file_path"],
                "document": doc["document"],
                "first_character_index": doc["metadata"]["first_character_index"],
                "last_character_index": doc["metadata"]["last_character_index"],
                "score": total_doc_score
            })

        top_docs = self.ranking_documents()
        return top_docs



class DatasetSearching:

    def __init__(self, indexed_data: dict,
                 dataset_path: str,
                 top_k: int,
                 save_directory: str):

        self.indexed_data = indexed_data
        self.dataset_path = dataset_path
        self.top_k = top_k
        self.save_directory = save_directory


    def load_dataset(self) -> dict:
        try:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                dataset = json.load(f)
        except Exception as e:
            print(f"ERROR: Issue while fetching data from '{self.dataset_path}': {e}")
            exit(1)

        return dataset


    def save_results(self, final: dict) -> None:
        os.makedirs(self.save_directory, exist_ok=True)
        file_name = os.path.basename(self.dataset_path)
        file_path = os.path.join(self.save_directory, file_name)

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(final, f, indent=2)
        print(f"Result Saved to {file_path}")


    def simulate(self) -> None:
        try:
            self.documents_scores = []

            dataset = self.load_dataset()
            rag_questions = dataset["rag_questions"]

            valid_dataset = RagDataset(rag_questions=rag_questions)
            dataset_search_results = []

            for query in valid_dataset.rag_questions:
                question_id = query.question_id
                question = query.question

                search_engine = Searching(self.indexed_data, question, self.top_k)
                top_docs = search_engine.simulate()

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
        