Antony's RAG Telegram Bot

This project implements a Retrieval-Augmented Generation (RAG) system integrated with a Telegram bot. It allows users to ask questions against a predefined set of documents (the "knowledge base"). The bot retrieves the most relevant document chunks and uses them as context for a Large Language Model (LLM) to generate an accurate, grounded response. The bot also maintains context by remembering the last three interactions per user.

Features

Retrieval-Augmented Generation (RAG): Answers are grounded in the provided document set, minimizing hallucination.

Persistent Embeddings: Document embeddings are generated once and saved to disk (knowledge_base_embeddings.pkl) to avoid costly regeneration on every startup.

Chat History Awareness: The bot remembers the last 3 interactions for conversational continuity.

Telegram Interface: Easy interaction via the Telegram /ask command.

How to Run Locally

Prerequisites

Python: Python 3.8+

Dependencies: Install the required libraries.

API Keys: You need an OpenAI API Key and a Telegram Bot Token.

1. Project Setup

First, install the necessary Python packages:

pip install python-telegram-bot openai numpy python-dotenv



graph TD
    A[User Query via Telegram /ask] --> B(Telegram Bot Handler);
    B --> C{Load/Retrieve Chat History};
    B --> D[OpenAI API: Get Query Embedding];
    D --> E{Vector Store: KNOWLEDGE_BASE};
    E -- Cosine Similarity Search --> F[Top K Relevant Chunks];
    F --> G(Combine: History + Chunks + Query);
    C --> G;
    G --> H[OpenAI API: LLM Call gpt-3.5-turbo];
    H -- Grounded Answer --> I[Update Chat History];
    I --> J(Reply to User via Telegram);
```

### RAG Workflow Steps

1.  **Query & History:** The Telegram handler receives the `/ask` command and loads the user's recent chat history.
2.  **Embedding:** The user's new query is converted into a vector embedding.
3.  **Retrieval:** This vector is compared against all pre-calculated document chunk embeddings in the `KNOWLEDGE_BASE`. The top 3 most similar chunks are retrieved.
4.  **Prompt Construction:** The retrieved chunks, the chat history, and the user's original query are packaged into a single, comprehensive prompt for the LLM.
5.  **Generation:** The LLM generates a grounded answer, using the context provided.
6.  **Response & Update:** The final answer is sent to the user on Telegram, and the new interaction (user query + bot answer) is saved to the user's chat history.