import textwrap
from typing import Any
import os
import json
from tqdm import tqdm
from src.schemas.schemas import MinimalAnswer, StudentSearchResultsAndAnswer


class SingleQueryAnswer:

    def __init__(self, k: int, llm: Any) -> None:
        self.k: int = k
        self.llm: Any = llm

    def get_chunks(self, search_results: list[dict]) -> list[dict]:
        sources = []
        for result in search_results:
            try:
                with open(result["file_path"], "r", encoding="utf-8") as f:
                    content = f.read()
            except (OSError, UnicodeDecodeError) as err:
                print(f"ERROR: {err}")
                continue

            sources.append({
                "file": result["file_path"],
                "text": content[
                    result["first_character_index"]:result[
                        "last_character_index"
                    ]
                ],
            })
        return sources

    def build_prompt(self, query: str, search_results: list[dict]) -> str:
        sources = self.get_chunks(search_results)

        context = "\n\n".join(
            f"[Source {i} | file: {src['file']}]\n{src['text']}"
            for i, src in enumerate(sources, start=1)
        )

        NO_ANSWER = "I don't know based on the provided sources."
        SYSTEM = textwrap.dedent(f"""\
            You answer questions about the vLLM codebase.
            Use ONLY the code excerpts provided.
            Keep identifiers and values exactly as written.
            Never invent anything.
            If the excerpts do not contain the answer, reply exactly:\
            {NO_ANSWER}
            Answer in 1 to 3 short sentences.""")

        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user",
             "content": f"Code excerpts:\n{context}\n\nQuestion: {query}"},
        ]

        return self.llm.tokenizer.apply_chat_template(  # type: ignore
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

    def generate_answer(self,
                        query: str,
                        search_results: list,
                        max_new_tokens: int = 256) -> str:

        if not query.strip():
            return "Please provide a question."

        if not search_results:
            return "I cannot determine this from the provided code."

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")

        prompt = self.build_prompt(query, search_results)

        output: list[dict[str, str]] = self.llm(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )

        # print("LLM Response: ", output[0]["generated_text"].strip())
        return output[0]["generated_text"].strip()


class DatasetAnswer:

    def __init__(self,
                 student_search_results_path: str,
                 search_results: list,
                 k: int,
                 llm: Any,
                 save_directory: str) -> None:
        self.student_search_results_path: str = student_search_results_path
        self.search_results: list = search_results
        self.save_directory: str = save_directory
        self.llm: Any = llm
        self.k: int = k

    def save_answers(self,
                     validated_answers: StudentSearchResultsAndAnswer
                     ) -> None:
        clean_validated_answers = validated_answers.model_dump()
        try:
            os.makedirs(self.save_directory, exist_ok=True)
            file_name = os.path.basename(self.student_search_results_path)
            file_path = os.path.join(self.save_directory, file_name)

            with open(file_path, "w") as f:
                json.dump(clean_validated_answers, f, indent=2)
            print(f"Result Saved to {file_path}")

        except Exception as e:
            print(f"ERROR: Issue while saving data to {file_path}. {e}")

    def simulate(self) -> None:
        answer_engine = SingleQueryAnswer(0, self.llm)
        answer_results = []

        for result in tqdm(self.search_results):
            question_id = result["question_id"]
            question = result["question"]
            retrieved_sources = result["retrieved_sources"]

            response = answer_engine.generate_answer(question,
                                                     retrieved_sources)

            answer_results.append(
                MinimalAnswer(
                    question_id=question_id,
                    question=question,
                    retrieved_sources=retrieved_sources,
                    answer=response
                )
            )

        validated_answers = StudentSearchResultsAndAnswer(
            search_results=answer_results,
            k=self.k
        )

        self.save_answers(validated_answers)
