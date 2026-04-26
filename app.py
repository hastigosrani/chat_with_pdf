import streamlit as st
# from dotenv import load_dotenv
import pickle
from PyPDF2 import PdfReader
from streamlit_extras.add_vertical_space import add_vertical_space
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import os


with st.sidebar:
    st.title('Chat with pdf')
    st.markdown('''
        This app is an LLM powered chatbot built using:
        - [Streamlit](https://streamlit.io/)
        - [LangChain](https://python.langchain.com/)
        - [llama3](https://ollama.com/library/llama3) LLM model

     ''')
    add_vertical_space(5)
    st.write('Deep Learning Project')


def main():
    st.header('Chat with PDF!')
    # load_dotenv()

    #uplaod pdf
    pdf = st.file_uploader("Upload your file", type ='pdf')
    if pdf:
        st.success(f"Uploaded: {pdf.name}")
    else:
        st.info("Upload a PDF to continue")


    if pdf is not None:

        #read pdf
        pdf_reader = PdfReader(pdf)
        
        #write content of pdf 
        text = "" 
        for page in pdf_reader.pages:
            text += page.extract_text() or ""

        #st.write(text)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000,
            chunk_overlap = 200,
            length_function = len
        )

        chunks = text_splitter.split_text(text=text)

        store_name = pdf.name[:-4]

        if os.path.exists(f"{store_name}.pkl"):
            with open(f"{store_name}.pkl", "rb") as f:
                VectorStore = pickle.load(f)
            # st.write("Embeddings loaded from the Disk")
        else:
            embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )

            VectorStore = FAISS.from_texts(chunks,embedding=embeddings)

            with open (f"{store_name}.pkl","wb") as f:
                pickle.dump(VectorStore, f)
            #st.write("Embeddings computation completed")

        #user question input
        query = st.text_input("Ask questions about your PDF file: ")
        # st.write(query)

        if query:
            docs = VectorStore.similarity_search(query=query, k=3)
            llm = Ollama(model="llama3")
            # Create the QA chain with your VectorStore
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=VectorStore.as_retriever(),
                chain_type="stuff"
            )

            response = qa_chain.run(query)
            st.write(response)
        #st.write(chunks)


if __name__ == '__main__':
    main()