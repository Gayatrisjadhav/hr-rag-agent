from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Retriever:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = None

    def build_index(self, docs):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        documents = []
        for i, doc in enumerate(docs):
            chunks = text_splitter.split_text(doc)
            for j, chunk in enumerate(chunks):
                documents.append(Document(page_content=chunk, metadata={"source": f"policy_{i}_chunk_{j}"}))
        self.vectorstore = FAISS.from_documents(documents, self.embeddings)
        self.vectorstore.save_local("faiss_index")
        print("✅ FAISS index built and saved successfully.")

    def load_index(self):
        if os.path.exists("faiss_index"):
            self.vectorstore = FAISS.load_local(
                "faiss_index",
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            print("✅ FAISS index loaded successfully.")
        else:
            raise FileNotFoundError("FAISS index not found. Please build it first using retriever.build_index().")

    def retrieve(self, query, top_k=3):
        if self.vectorstore is None:
            self.load_index()
        results = self.vectorstore.similarity_search(query, k=top_k)
        return results
