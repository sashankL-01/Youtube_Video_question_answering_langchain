# pip install langchain langchain-community langchain-google-genai langchain-text-splitters python-dotenv faiss-cpu
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")


def load_youtube_video(video_url: str):
    loader = YoutubeLoader.from_youtube_url(video_url, add_video_info=True)
    documents = loader.load()
    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(documents)
    return split_docs


def create_vector_store(documents):
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store


def create_llm_chain():
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a helpful assistant. Use the context below to answer the question.\n\n"
            "Context:\n{context}\n\nQuestion:\n{question}"
        ),
    )
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.4)
    llm_chain = LLMChain(llm=llm, prompt=prompt)
    return llm_chain


def answer_query(vector_store, llm_chain, query: str):
    docs = vector_store.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])
    response = llm_chain.run(context=context, question=query)
    return response


def process_youtube_video(video_url: str):
    documents = load_youtube_video(video_url)
    split_docs = split_documents(documents)
    vector_store = create_vector_store(split_docs)
    llm_chain = create_llm_chain()
    return vector_store, llm_chain


if __name__ == "__main__":
    video_url = "https://www.youtube.com/watch?v=your_video_id_here"
    vector_store, llm_chain = process_youtube_video(video_url)
    answer = answer_query(vector_store, llm_chain, "What is this video about?")
    print(answer)
