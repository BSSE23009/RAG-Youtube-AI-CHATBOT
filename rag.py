from pytube import YouTube
from pytube.exceptions import VideoUnavailable

import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import ssl
import certifi
import urllib.request as request

load_dotenv()

# SSL fix to use certifi certs
ssl_context = ssl.create_default_context(cafile=certifi.where())
original_urlopen = request.urlopen

def urlopen_with_certifi(*args, **kwargs):
    if 'context' not in kwargs:
        kwargs['context'] = ssl_context
    return original_urlopen(*args, **kwargs)

request.urlopen = urlopen_with_certifi

def get_captions(video_url: str) -> str:

    try:
        yt = YouTube(video_url)
        caption = yt.captions.get_by_language_code('en')
        if caption:
            return caption.generate_srt_captions()
        else:
            return "No captions found."
    except VideoUnavailable:
        return "Video unavailable."
    except Exception as e:
        return f"Error: {e}"
    


# Step 2: Split transcript into chunks
def text_splitter(transcript):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])
    return chunks

# Step 3: Format retrieved documents into a single string
def format_docs(retrieved_docs):
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context

# Streamlit UI
st.set_page_config(page_title="YouTube Video Chatbot", page_icon="🎥", layout="centered")

st.title("🎥 YouTube Video Chatbot")

st.markdown(
    """
    Welcome! This app extracts English subtitles from any YouTube video and answers your questions using those subtitles as context.
    
    Simply enter a YouTube video URL and type your question below, then click **Get Answer**.  
    Powered by LangChain and OpenAI's GPT-3.5-turbo model.
    """
)
video_url = st.text_input("Enter YouTube video URL")
question = st.text_input("Enter your question")

if st.button("Get Answer"):
    if not video_url or not question:
        st.warning("Please enter both the video URL and a question.")
    else:
        with st.spinner("Processing..."):
            # Get transcript
            transcript_text = get_captions(video_url)

            # Check if transcript fetching was successful:
            if transcript_text.startswith("Error:"):
                st.error(f"Failed to get captions: {transcript_text}")
            else:
                # Proceed as usual only if no error
                chunks = text_splitter(transcript_text)

                embedding = OpenAIEmbeddings(model="text-embedding-ada-002")
                vector_store = FAISS.from_documents(chunks, embedding)
                retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 2})

                retrieved_docs = retriever.get_relevant_documents(question)

                # Display retrieved docs for debug
                st.subheader("Retrieved Context Chunks")
                for i, doc in enumerate(retrieved_docs):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.write(doc.page_content)

                context = format_docs(retrieved_docs)

                # Create RAG prompt
                template = PromptTemplate(
                    template="You are a helpful assistant. Answer the question using only the context. "
                             "If not found, say you don't know. "
                             "Question: {question} \nContext: {context}",
                    input_variables=["question", "context"]
                )

                prompt_text = template.format(question=question, context=context)
                st.subheader("Prompt Passed to the Model")
                st.code(prompt_text, language="markdown")

                parser = StrOutputParser()
                main_chain = ChatOpenAI(model="gpt-3.5-turbo") | parser

                # Get answer
                answer = main_chain.invoke(prompt_text)

                st.subheader("Answer")
                st.write(answer)

# Footer 
st.markdown("---")
st.markdown(
    """
    <p style='text-align:center; font-size:16px; font-weight:bold; color:#4B8BBE; margin-top:20px;'>
        Created by Manan Ch
    </p>
    """, 
    unsafe_allow_html=True
)