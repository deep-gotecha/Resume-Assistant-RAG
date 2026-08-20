# Resume Assistant RAG

A Retrieval-Augmented Generation (RAG) application built using:

- Streamlit
- LangChain
- Gemini
- ChromaDB

## Features

- Upload Resume PDF
- Extract Resume Content
- Chunk Text
- Create Embeddings
- Store in ChromaDB
- Ask Resume-Based Questions
- Semantic Search
- AI Generated Answers

## Tech Stack

- Python
- Streamlit
- LangChain
- Gemini API
- ChromaDB

## Installation

```bash
git clone <repo-url>

cd Resume_Assistant_RAG

pip install -r requirements.txt
```

Create .env

```env
GOOGLE_API_KEY=your_api_key
```

Run:

```bash
streamlit run app.py
```

## Example Questions

- What skills does Deep have?
- What projects are listed?
- What is the educational background?
- What tools has Deep worked with?
- What is the phone number of Deep?