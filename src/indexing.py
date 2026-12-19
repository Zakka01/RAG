import math, re, json, os, numpy as np
from collections import defaultdict
from src.models.config import IndexConfig
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownTextSplitter, PythonCodeTextSplitter
from src.helpers import tokenize, get_embedding_model
from sentence_transformers import SentenceTransformer




class MarkdownChunker:

    def __init__(self, config: IndexConfig, md_files: list) -> None:
        self.config: IndexConfig = config
        self.files: list = md_files
        self.documents: list = []

        self.markdown_splitter: MarkdownTextSplitter = MarkdownTextSplitter(
            chunk_size=config.max_chunk_size,
            chunk_overlap=200,
            add_start_index=True
        )


    def slicing_fallback(self, doc: Document) -> None:
        content = doc.page_content
        file = metadata["file_path"]
        metadata = doc.metadata
        orginal_start_index = metadata["start_index"]

        for i in range(0, len(content), self.config.max_chunk_size):
            part = content[i:i + self.config.max_chunk_size]

            new_start_index = orginal_start_index + i
            new_end_index = new_start_index + len(part)

            new_metadata = {
                "file_path": file,
                "first_character_index": new_start_index,
                "last_character_index": new_end_index,
            }

            new_doc = Document(
                page_content=part,
                metadata=new_metadata
            )
            self.documents.append(new_doc)


    def prepare_documents(self) -> None:
        try:
            for file in self.files:
                with open(file, "r") as f:
                    content = f.read()
                    self.split(file, content)
            self.validate_documents()
        except Exception as err:
            print(f"ERROR: {err}")


    def split(self, file: str, content: str):
        documents = self.markdown_splitter.create_documents(
            [content],
            metadatas=[{"file_path": file}]
        )

        for doc in documents:
            start_idx = doc.metadata["start_index"]
            end_idx = start_idx + len(doc.page_content)
            doc.metadata = {
                "file_path": file,
                "first_character_index": start_idx,
                "last_character_index": end_idx
            }
            self.documents.append(doc)


    def validate_documents(self) -> None:
        docs = self.documents.copy()
        for doc in docs:
            if len(doc.page_content) > self.config.max_chunk_size:
                self.slicing_fallback(doc)
                self.documents.remove(doc)

            elif doc.page_content.strip() == "":
                self.documents.remove(doc)


class CodeChunker:

    def __init__(self, config: IndexConfig, py_files: list) -> None:
        self.config: IndexConfig = config
        self.files: list = py_files
        self.documents: list = []
        self.code_splitter: PythonCodeTextSplitter = PythonCodeTextSplitter(
            chunk_size=self.config.max_chunk_size,
            chunk_overlap = 200,
            add_start_index=True
        )


    def slicing_fallback(self, doc: Document) -> None:
        try:
            content = doc.page_content
            metadata = doc.metadata
            orginal_start_index = metadata["start_index"]
            file = metadata["file_path"]

            for i in range(0, len(content), self.config.max_chunk_size):
                part = content[i:i + self.config.max_chunk_size]

                new_start_index = orginal_start_index + i
                new_end_index = new_start_index + len(part)

                new_metadata = {
                    "file_path": file,
                    "first_character_index": new_start_index,
                    "last_character_index": new_end_index,
                }

                new_doc = Document(
                    page_content=part,
                    metadata=new_metadata
                )

                self.documents.append(new_doc)
        except Exception as err:
            print(f"ERROR: {err}")


    def prepare_documents(self) -> None:
        try:
            for file in self.files:
                with open(file, "r") as f:
                    content = f.read()
                    self.split(file, content)
            self.validate_documents()
        except Exception as err:
            print(f"ERROR: {err}")


    def split(self, file: str, content: str):
        try:
            documents = self.code_splitter.create_documents(
                [content],
                metadatas=[{"file_path": file}]
            )

            for doc in documents:
                start_idx = doc.metadata["start_index"]
                end_idx = start_idx + len(doc.page_content)

                doc.metadata = {
                    "file_path": file,
                    "first_character_index": start_idx,
                    "last_character_index": end_idx
                }
                self.documents.append(doc)

        except Exception as err:
            print(f"ERROR: {err}")


    def validate_documents(self) -> None:
        try:

            docs = self.documents.copy()
            for doc in docs:

                if len(doc.page_content) > self.config.max_chunk_size:
                    self.slicing_fallback(doc)
                    self.documents.remove(doc)

                elif doc.page_content.strip() == "":
                    self.documents.remove(doc)

        except Exception as err:
            print(f"ERROR: {err}")



class SemanticEmbeddings:

    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.model = get_embedding_model()


    def get_vectors(self):
        embeddings = self.model.encode(
            [doc.page_content for doc in self.documents],
            batch_size=32,
            show_progress_bar=True
        )
        np.save("data/processed/embeddings.npy", embeddings)

        # also save the metadata , each embedding mapped with its metadata
        metadata = [doc.metadata for doc in self.documents]
        with open("data/processed/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)




class IndexingPipeline:
    
    def __init__(self, max_chunk_size, is_semantic):
        self.max_chunk_size = max_chunk_size
        self.is_semantic = is_semantic

        self.root_dir = "data/raw/vllm-0.10.1"
        self.py_files = []
        self.md_files = []

        self.documents = []

        self.vocab_statics = {}
        self.documents_statics = []
        self.global_statics = {}

        self.filepath = "data/processed/indexed_data.json"

        self.IMPORT_RE = re.compile(
            r"^[ \t]*(?:from[ \t]+\S+[ \t]+)?import[ \t]+(?:\([^)]*\)|[^\n]*)",
            re.MULTILINE,
        )


    def load_files(self) -> None:
        for dir_path, dir_names, file_names in os.walk(self.root_dir):
            for file in file_names:

                if file.endswith(".py"):
                    self.py_files.append(os.path.join(dir_path, file))

                elif file.endswith(".md"):
                    self.md_files.append(os.path.join(dir_path, file))


    def get_avg_doc_length(self) -> float | int:
        total_docs_length = 0

        if len(self.documents) == 0:
            return 0

        for doc in self.documents_statics:
            total_docs_length += doc["document_length"]

        return round(total_docs_length / len(self.documents), 3)


    def get_term_frequency(self, pieces) -> dict:
        tf_dict = defaultdict(int)

        for piece in pieces:
            tf_dict[piece] += 1

        return dict(tf_dict)


    def get_documents_statics(self, doc: Document, pieces: list[str]) -> None:
        heading_terms = set()

        for line in doc.page_content.splitlines():
            if line.lstrip().startswith("#"):
                for token in tokenize(line):
                    heading_terms.add(token)

        self.documents_statics.append({
            "document": doc.page_content,
            "metadata": doc.metadata,
            "document_length": len(pieces),
            "TF_each_word": self.get_term_frequency(pieces),
            "heading_terms": list(heading_terms),
        })


    def calculate_document_frequency(self, pieces: list[str]) -> None:
        for piece in set(pieces):
            self.vocab_statics.setdefault(piece, {"df": 0})["df"] += 1


    def calculate_inverse_df(self, term: str) -> None:
        """ 
            IDF - Score that measures rarity 
            How uncommon a word is across
            a whole collection of documents
        """

        term_df = self.vocab_statics[term]["df"]
        number_of_docs = len(self.documents)
        fraction = 1 + (number_of_docs - term_df + 0.5) / (term_df + 0.5)

        result = math.log(fraction)
        self.vocab_statics[term]["idf"] = result


    def get_global_length_statics(self) -> None:
        self.global_statics["total_number_of_docs"] = len(self.documents)
        self.global_statics["avg_docs_length"] = self.get_avg_doc_length()


    def save_data(self) -> None:
        data = {
            "global_statics": self.global_statics,
            "documents_statics": self.documents_statics,
            "vocab_statics": self.vocab_statics
        }

        try:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

        except Exception as e:
            print(f"ERROR: Issue while saving data to '{self.filepath}': {e}")
            exit(1)


    def simulate(self) -> None:
        try:
            config = IndexConfig(max_chunk_size=self.max_chunk_size)

            self.load_files()

            markdown_chunker = MarkdownChunker(config, self.md_files)
            code_chunker = CodeChunker(config, self.py_files)

            markdown_chunker.prepare_documents()
            code_chunker.prepare_documents()

            self.documents = (
                markdown_chunker.documents + code_chunker.documents
            )

            if not self.documents:
                raise Exception("No Document to Index, Documents List is empty")

            #calculation statics for each doc
            for doc in self.documents:

                # tokenize the chunk ( pieces )
                filepath = doc.metadata["file_path"]
                text = doc.page_content
                if filepath.endswith(".py"):
                    text = self.IMPORT_RE.sub("", text)

                name = os.path.splitext(os.path.basename(filepath))[0]
                pieces = tokenize(text) + tokenize(name)

                # statics about each doc & terms frequency (TF) and document frequency 
                self.get_documents_statics(doc, pieces)
                self.calculate_document_frequency(pieces)

            # calcute inverse document frequency (IDF)
            for term in self.vocab_statics:
                self.calculate_inverse_df(term)

            # docs length and average 
            self.get_global_length_statics()

            # save indexed data To /data/processed
            self.save_data()

            # Bonus - Semantic Embedding
            if self.is_semantic == "true":
                semantic_embeddings = SemanticEmbeddings(self.documents)
                semantic_embeddings.get_vectors()

            print("Ingestion complete! Indices saved under data/processed/")

        except Exception as err:
            print(f"ERROR: {err}")
