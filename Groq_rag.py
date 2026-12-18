import streamlit as st
from langchain_docling import DoclingLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_classic.vectorstores import FAISS
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_groq import ChatGroq
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import AIMessage,HumanMessage
from groq import AuthenticationError, APIError,APIConnectionError
from openai import APIConnectionError as OpenAIAPIConnectionError,APIError as OpenAIAPIError
import os 
import tempfile

MAX_FILE = 5
FILE_SIZE = 20 *1024 *1024
st.title('GROQ_RAG with chat history')
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
st.session_state.uploaded_files =st.file_uploader("Upload your documents maximum is 5",max_upload_size=20,accept_multiple_files=True,type=['pdf','csv','txt'])
uploaded_files = st.session_state.uploaded_files
if uploaded_files:
    if len(uploaded_files)>MAX_FILE:
        st.error("Not more that 5 files uploaded")
    else:
        for file in uploaded_files:
            if file.size>FILE_SIZE:
                st.error('Upload limit is 20MB per file')
if uploaded_files:
    for file in uploaded_files:
        st.write(file.name)
        st.write(f'{file.size/(1024*1024):.2f}MB')
def uploaded_file(uploaded_files):
    all_docs=[]

    for file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(file.name)[1]
        ) as temp_file:

            temp_file.write(file.getvalue())
            temp_path = temp_file.name

        try:
            loader = DoclingLoader(file_path=temp_path)
            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = file.name

            all_docs.extend(docs)
        
        finally:
            os.remove(temp_path)
    return all_docs

def generate_embeddings(embedding_api_key):
    if "vector_store" not in st.session_state:
        
        st.session_state.docs = uploaded_file(uploaded_files)
        st.session_state.splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.chunks = st.session_state.splitter.split_documents(st.session_state.docs)
        st.session_state.embeddings = OpenAIEmbeddings(model ='text-embedding-3-small',api_key=embedding_api_key)
        st.session_state.vector_store = FAISS.from_documents(st.session_state.chunks,embedding=st.session_state.embeddings)
        
        
st.session_state.openai_api=st.sidebar.text_input('Enter OpenAI embedding API key:',type='password')
st.session_state.groq_api = st.sidebar.text_input('Enter Groq API key:',type='password')
if st.button('Generate Embeddings'):
     try:
        with st.spinner("Generating embeddings..."):
            generate_embeddings(st.session_state.openai_api)

        st.success("Embeddings generated successfully!")
     except (OpenAIAPIError,OpenAIAPIConnectionError) as e:
        st.error(f"Enter valid OpenAI API key{e}")
input = st.chat_input('Enter user query from uploaded documents')
for message in st.session_state.chat_history:
    with st.chat_message(message.type):
        st.write(message.content)
if input:
    llm = ChatGroq(model='openai/gpt-oss-120b',api_key=st.session_state.groq_api)
    qa_prompt = ChatPromptTemplate.from_messages([('system', """ Youre a helpful AI assistant. Only Answer the user's question using following context and if insufficient context is available stricly respond with 'Sorry! I do not have sufficient context related to your query'.
            Context:
            {context}"""),MessagesPlaceholder(variable_name='chat_history'),
            ('human','{input}')])
    stuff_documents_chain=create_stuff_documents_chain(llm,qa_prompt)
    
    compressor = LLMChainExtractor.from_llm(llm)
    retriever = st.session_state.vector_store.as_retriever(search_kwargs = {'k':2})
 
    if input and 'vector_store' not in st.session_state:
    
            st.error('Embedding not generated')    

    hist_prompt = ChatPromptTemplate.from_messages([('system','search for older conversation and remember them if the user ask answer then'),
                                                    MessagesPlaceholder(variable_name='chat_history'),('human','{input}')])
    
    rag_hist_chain = create_history_aware_retriever(llm,retriever,hist_prompt)
    rag_chain = create_retrieval_chain(rag_hist_chain,stuff_documents_chain)
    try:
        response = rag_chain.invoke({'input':input,'chat_history':st.session_state.chat_history})
    except (Exception,AuthenticationError,APIError,APIConnectionError) as e:
        st.error(f"Something went wrong: {e}")

    try :
        st.session_state.chat_history.extend([(HumanMessage(content=input)),(AIMessage(content=response['answer']))])
    

        with st.chat_message("human"):
            st.write(input)
        with st.chat_message("ai"):
            st.write(response['answer'])
        with st.expander("Content from Documents:"):
            if 'context' in response:
                for i,docs in enumerate(response['context']):
                    st.write(docs.page_content)
                    st.write("____________________________________________________________________________")
    except (Exception,NameError) as e:
            st.error("Please enter valid API keys")
    
