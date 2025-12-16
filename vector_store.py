from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from ingest import docs

embeddings = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(docs, embeddings)
vectorstore.save_local("faiss_index")

print("FAISS vector store created")
