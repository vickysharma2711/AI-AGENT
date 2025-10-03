# Multi-PDF Q&A & Explanation Bot

## Overview
This project is a **Multi-PDF Question-Answering system with explanations**, leveraging **LangChain**, **Groq Chat LLM**, and **OpenAI embeddings**.  

The system allows users to:
- Query multiple PDF documents
- Retrieve relevant sections semantically using embeddings
- Generate concise answers with the LLM
- Provide simple explanations for the answers
- Track the sources of the retrieved documents

**Key Features:**
- Semantic search with **FAISS vector store**
- Multi-step retrieval and response pipeline using **LangChain Runnable API**
- Custom prompts for answers and explanations
- Returns both **answers** and **simplified explanations** along with **source references**
- Supports multi-line and complex queries

---

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/multi-pdf-qna-explanation.git
cd multi-pdf-qna-explanation
