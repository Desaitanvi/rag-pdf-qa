PDF Question & Answer App

Upload a PDF, ask a question in plain English and get an answer with the page numbers it came from.

Try it: https://rag-pdf-app-gw5pttehjwvphgkbumsidn.streamlit.app

What it can do
Reads an uploaded PDF
Answers questions from the document's content
Shows the source pages and text
Says so when it can't find the answer
How it works
The PDF is split into small sections.
The sections closest to your question are found.
An AI model writes an answer from those sections.

This technique is called RAG (Retrieval-Augmented Generation).

Built with

Python · LangChain · ChromaDB · Sentence Transformers · Groq (gpt-oss-120b) · Streamlit

Run it yourself
bash
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
streamlit run app.py

Demo project: each question is answered on its own, without memory of earlier questions.
