import json
from src.schemas.schemas import RagDataset, StudentSearchResults


class Evaluate:

    def __init__(self,
                 student_search_results_path: str,
                 dataset_path: str) -> None:
        self.student_search_results_path: str = student_search_results_path
        self.dataset_path: str = dataset_path

    def load_data(self, file_path: str) -> dict:  # type: ignore[return]
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data: dict = json.load(f)
                return data
        except Exception as e:
            print(f"ERROR: Issue while fetching data from {file_path} - {e}")

    def get_data(self) -> tuple[list[dict], dict]:

        # AnsweredQuestions Dataset
        rag_answered_questions = self.load_data(self.dataset_path).get(
            "rag_questions"
        )
        valid_rag_answered_questions = RagDataset(
            rag_questions=rag_answered_questions
        )
        if not valid_rag_answered_questions.rag_questions:
            print("ERROR: the ground-truth dataset is empty")
            return  # type: ignore[return-value]

        # /Output/search_results
        student_search_results = self.load_data(
            self.student_search_results_path)
        search_results, k = student_search_results.get(
            "search_results"), student_search_results.get("k")
        valid_student_search_results = StudentSearchResults(
            search_results=search_results,
            k=k)

        if not valid_student_search_results.search_results:
            print("ERROR: the search results are empty, nothing to evaluate")
            return  # type: ignore[return-value]
        if valid_student_search_results.k < 1:
            print("ERROR: k must be at least 1")
            return  # type: ignore[return-value]

        return (valid_rag_answered_questions.model_dump()["rag_questions"],
                valid_student_search_results.model_dump())

    def is_src_found(self, subject_src: dict, student_src: dict) -> bool:

        if subject_src["file_path"] != student_src["file_path"]:
            return False

        # calculate intersection - how much overlapping characters
        start = max(
            subject_src["first_character_index"],
            student_src["first_character_index"]
        )
        end = min(
            subject_src["last_character_index"],
            student_src["last_character_index"]
        )
        intersection = max(0, end - start)

        # calculate union, how much character they both cover
        start = min(
            subject_src["first_character_index"],
            student_src["first_character_index"]
        )
        end = max(
            subject_src["last_character_index"],
            student_src["last_character_index"]
        )
        union = end - start

        # final - calculate Intersection over Union
        iou = intersection / union if union > 0 else 0
        return iou >= 0.05

    def simulate(self) -> None:

        try:
            answered_dataset, output_search_results = self.get_data()
            top_k = output_search_results["k"]
            recalls: dict[int, list[float]] = {k: [] for k in [1, 3, 5, 10]}
            student_sources_lookup = {}

            # my sources for each question
            for output_res in output_search_results["search_results"]:
                student_sources_lookup[output_res[
                    "question_id"]] = output_res["retrieved_sources"]

            # dataset_sources
            for question in answered_dataset:
                qid = question["question_id"]
                subject_sources = question.get("sources", [])
                if not subject_sources:
                    continue

                student_sources = student_sources_lookup.get(qid, [])

                for k in recalls:
                    if k > top_k:
                        break

                    top_k_student_sources = student_sources[:k]
                    found = 0

                    for subject_src in subject_sources:
                        for student_src in top_k_student_sources:
                            if self.is_src_found(subject_src, student_src):
                                found += 1
                                break

                    recalls[k].append(found / len(subject_sources))

            for k, lst in recalls.items():
                if k <= top_k:
                    print(k, ": ", sum(lst))

        except Exception as e:
            print(f"ERROR: {e}")
