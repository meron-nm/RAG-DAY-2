from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# -----------------------------------------
# 1️⃣ Sample Documents
# -----------------------------------------

documents = [
    "I am a third-year Computer Science student at Addis Ababa University with a strong interest in technology and AI.",
    "My project is titled as Design and Implementation of a Semantic Vector Search Engine",
    "I have hands-on experience in programming and software development.",
    "From my achievements, I can mention academic projects in software development and good problem-solving and debugging skills",
    "My goal is to grow as a software developer while gaining hands-on experience in AI and modern technologies, contributing to innovative projects, and continuously improving my skills"
]

docs = [Document(page_content=text) for text in documents]

# -----------------------------------------
# 2️⃣ Load Embedding Model
# -----------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------------------
# 3️⃣ Create Vector Store
# -----------------------------------------

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("Vector database created successfully.")

# -----------------------------------------
# 4️⃣ Similarity Search Function
# -----------------------------------------

def search_query(query, top_k=2):
    print(f"\n🔎 Query: {query}")
    print(f"Top-K: {top_k}")

    results = vectorstore.similarity_search(query, k=top_k)

    for i, result in enumerate(results):
        print(f"\nResult {i+1}:")
        print(result.page_content)

# -----------------------------------------
# 5️⃣ Run Example Searches
# -----------------------------------------

search_query("What is my goal?", top_k=3)
search_query("Tell me about my experience", top_k=2)
search_query("Tell me about the project", top_k=2)
#Query: What is my goal?
#Top-K: 3

#Result 1:
#My goal is to grow as a software developer while gaining hands-on experience in AI and modern technologies, contributing to innovative projects, and continuously improving my skills

#Result 2:
#My goal is to grow as a software developer while gaining hands-on experience in AI and modern technologies, contributing to innovative projects, and continuously improving my skills

#Result 3:
#My goal is to grow as a software developer while gaining hands-on experience in AI and modern technologies, contributing to innovative projects, and continuously improving my skills

#🔎 Query: Tell me about my experience
#Top-K: 2

#Result 1:
#Hands-on experience in programming and software development.

#Result 2:
#Hands-on experience in programming and software development.

#🔎 Query: Tell me about the project
#Top-K: 2

#Result 1:
#From my achievements i can mention academic projects in software development and good problem-solving and debugging skills

#Result 2:
#My project is titled as Design and Implementation of a Semantic Vector Search Engine