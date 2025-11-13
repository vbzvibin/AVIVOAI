import os
import re
import numpy as np
import pickle
from dotenv import load_dotenv
from openai import OpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

# --- Configuration and Initialization ---

# 1. Load environment variables
load_dotenv()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not TELEGRAM_BOT_TOKEN or not OPENAI_API_KEY:
    # Note: In a live environment, you would use a proper logging system.
    print("FATAL ERROR: TELEGRAM_BOT_TOKEN or OPENAI_API_KEY not found in .env file.")
    # Exiting here prevents running the bot without keys
    exit()

# 2. Initialize OpenAI Client
client = OpenAI(api_key=OPENAI_API_KEY)
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-3.5-turbo"

# 3. Global settings and persistence file
KNOWLEDGE_BASE = [] # This will store {'text': chunk_text, 'embedding': numpy_array}
EMBEDDINGS_FILE = "knowledge_base_embeddings.pkl" # File to store embeddings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_HISTORY_INTERACTIONS = 3 # NEW: Maximum number of previous user/bot exchanges to remember

# --- RAG Utility Functions ---

def load_embeddings_from_file():
    """Attempts to load the KNOWLEDGE_BASE from a pickle file."""
    global KNOWLEDGE_BASE
    if os.path.exists(EMBEDDINGS_FILE):
        print(f"--- Loading Embeddings from File: {EMBEDDINGS_FILE} ---")
        try:
            with open(EMBEDDINGS_FILE, 'rb') as f:
                KNOWLEDGE_BASE = pickle.load(f)
            # The list contains dicts with 'embedding' as numpy arrays, which is correct.
            print(f"Successfully loaded {len(KNOWLEDGE_BASE)} chunks from file.")
            return True
        except Exception as e:
            # If the file is corrupted or unreadable, we log and return False to regenerate
            print(f"Error loading embeddings file ({EMBEDDINGS_FILE}): {e}. Will regenerate.")
            return False
    return False

def load_and_process_docs(doc_paths):
    """
    Loads documents, splits them into chunks, generates embeddings, and saves the results.
    This function is only called if load_embeddings_from_file returns False.
    """
    global KNOWLEDGE_BASE
    # Clear existing memory if load_embeddings_from_file failed
    KNOWLEDGE_BASE = []
    print("--- Generating and Saving Embeddings ---")
    
    all_chunks = []
    
    for path in doc_paths:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Simple chunking logic (split by double newline, then handle large chunks)
            sections = content.split('\n\n')
            
            for section in sections:
                if len(section) > CHUNK_SIZE:
                    # Very simple fallback for large sections (could be improved with tiktoken)
                    words = section.split()
                    temp_chunk = ""
                    for word in words:
                        if len(temp_chunk) + len(word) + 1 > CHUNK_SIZE:
                            all_chunks.append(temp_chunk.strip())
                            temp_chunk = word + " "
                        else:
                            temp_chunk += word + " "
                    if temp_chunk:
                            all_chunks.append(temp_chunk.strip())
                else:
                    if section.strip():
                        all_chunks.append(section.strip())

        except Exception as e:
            print(f"Error loading or chunking {path}: {e}")
            
    print(f"Generated {len(all_chunks)} chunks for embedding.")

    texts_to_embed = [chunk for chunk in all_chunks]
    
    try:
        response = client.embeddings.create(
            input=texts_to_embed,
            model=EMBEDDING_MODEL
        )
        
        for i, embedding_obj in enumerate(response.data):
            # Store the chunk text and its embedding vector as a numpy array
            KNOWLEDGE_BASE.append({
                'text': all_chunks[i],
                'embedding': np.array(embedding_obj.embedding)
            })
            
        print(f"Successfully embedded {len(KNOWLEDGE_BASE)} chunks.")

        # --- NEW: Save the generated embeddings to disk ---
        with open(EMBEDDINGS_FILE, 'wb') as f:
            pickle.dump(KNOWLEDGE_BASE, f)
        print(f"Embeddings successfully saved to {EMBEDDINGS_FILE}")
        # --- END NEW ---

    except Exception as e:
        print(f"Error during OpenAI embedding call: {e}")
        # Re-raise the exception to stop the bot if RAG setup fails critically
        raise

def get_embedding(text):
    """Generates an embedding vector for a given text query."""
    try:
        response = client.embeddings.create(
            input=text,
            model=EMBEDDING_MODEL
        )
        return np.array(response.data[0].embedding)
    except Exception as e:
        print(f"Embedding generation failed: {e}")
        return None

def retrieve_chunks(query_embedding, k=3):
    """Retrieves the top-k most relevant chunks from the KNOWLEDGE_BASE."""
    if not KNOWLEDGE_BASE:
        return []

    scores = []
    
    for item in KNOWLEDGE_BASE:
        # Cosine similarity is equivalent to dot product on normalized vectors
        similarity = np.dot(query_embedding, item['embedding'])
        scores.append((similarity, item['text']))
        
    # Sort by similarity (descending) and get top-k
    scores.sort(key=lambda x: x[0], reverse=True)
    
    top_chunks = [text for score, text in scores[:k]]
    return top_chunks

def generate_rag_response(query, context_chunks, chat_history):
    """Builds the prompt and calls the LLM for the final answer, incorporating chat history."""
    
    context = "\n\n---\n\n".join(context_chunks)
    
    # RAG System Prompt
    system_prompt = (
        "You are a helpful and knowledgeable assistant. "
        "Your answers should be based primarily on the **PROVIDED CONTEXT** and secondarily on the **CHAT HISTORY** for continuity. "
        "Use ONLY the provided context to answer the user's current query if possible. "
        "If the context does not contain the answer, state clearly that the "
        "information is not available in the knowledge base. "
        "Keep the answer concise and professional."
    )
    
    # Build message list: System -> History -> Current RAG Query
    messages = [
        {"role": "system", "content": system_prompt}
    ]
    
    # Add previous chat history
    messages.extend(chat_history)
    
    # Add the current RAG prompt as the latest user message.
    # We combine the query and the retrieved context into the final user prompt for the LLM.
    user_prompt_with_context = (
        f"Context to use:\n\n{context}\n\n"
        f"Based on the above context and the previous conversation, answer the following query: {query}"
    )
    messages.append({"role": "user", "content": user_prompt_with_context})
    
    print(f"\n--- Sending to LLM ---\nQuery: {query}\nContext Chunks: {len(context_chunks)}\nHistory Length: {len(chat_history)} messages")

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages, # Use the list with history
            temperature=0.1
        )
        return response.choices[0].message.content
        
    except Exception as e:
        return f"An error occurred while contacting the LLM: {e}"

# --- Telegram Bot Handlers ---

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sends a message when the command /start is issued."""
    await update.message.reply_text(
        'Welcome to the Simple RAG Bot! I can answer questions about the stored documents. Use /help to see available commands.'
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sends a message when the command /help is issued."""
    help_text = (
        "🤖 **Simple RAG Bot Commands** 🤖\n\n"
        "Use the `/ask` command to query the knowledge base.\n"
        "**I remember the last 3 interactions you had with me.**\n\n"
        "📖 **Usage:**\n"
        "`/ask What is the company's policy on remote work?`\n\n"
        "I will search my documents, retrieve the most relevant information, "
        "and generate a summarized answer based *only* on that context."
    )
    # Telegram markdown v2 requires special escaping for characters like '.'
    await update.message.reply_markdown_v2(
        re.escape(help_text)
    )


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles the /ask command and performs the RAG workflow, managing chat history."""
    
    if not KNOWLEDGE_BASE:
        await update.message.reply_text("The knowledge base is empty or failed to load/initialize. Please check the bot's console logs.")
        return
        
    query = " ".join(context.args)
    
    if not query:
        await update.message.reply_text("Please provide a query after /ask. Example: /ask What is the primary benefit of the Mediterranean Diet?")
        return

    # 1. Send initial typing status
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action='typing')
    
    # 2. History Management: Retrieve/Initialize
    # History is stored in context.user_data as a list of dicts [{'role': 'user', 'content': '...'}, ...]
    if 'chat_history' not in context.user_data:
        context.user_data['chat_history'] = []
    
    chat_history = context.user_data['chat_history']
    
    # 3. Get query embedding
    query_embedding = get_embedding(query)
    
    if query_embedding is None:
        await update.message.reply_text("I'm sorry, I couldn't process your query. The embedding service failed.")
        return
        
    # 4. Retrieve relevant chunks (k=3)
    relevant_chunks = retrieve_chunks(query_embedding, k=3)
    
    if not relevant_chunks:
        await update.message.reply_text("I could not find any relevant information in the knowledge base for your query.")
        return

    # 5. Generate the final answer using RAG and History
    final_answer = generate_rag_response(query, relevant_chunks, chat_history)
    
    # 6. Update History: Store the original query and the bot's response
    chat_history.append({"role": "user", "content": query})
    chat_history.append({"role": "assistant", "content": final_answer})
    
    # Trim history to the last MAX_HISTORY_INTERACTIONS interactions (2 messages per interaction)
    MAX_MESSAGES = MAX_HISTORY_INTERACTIONS * 2
    if len(chat_history) > MAX_MESSAGES:
        # Keep only the tail of the list
        context.user_data['chat_history'] = chat_history[-MAX_MESSAGES:]
    else:
        context.user_data['chat_history'] = chat_history
    
    # 7. Send the result back to the user
    await update.message.reply_text(final_answer)


async def fallback_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Responds to non-command messages asking them to use /ask."""
    await update.message.reply_text(
        "I am a specialized RAG bot. Please use the `/ask <query>` command to submit your questions, or `/help` for instructions."
    )

# --- Main Bot Execution ---

def main() -> None:
    """Start the bot and initialize the RAG knowledge base."""
    
    # 1. Initialize RAG Knowledge Base: Try to load first, then generate if necessary
    DOC_PATHS = ['kb_policy.txt', 'kb_recipe.md', 'kb_tech_faq.txt']
    try:
        # Attempt to load persistent embeddings first
        if not load_embeddings_from_file():
            # If loading failed or file didn't exist, regenerate and save
            load_and_process_docs(DOC_PATHS)
    except Exception as e:
        print(f"Critical RAG initialization failed: {e}")
        # The bot will start, but KNOWLEDGE_BASE will be empty, leading to a graceful failure in /ask

    # 2. Setup the Telegram Application Builder
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # 3. Register handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    # /ask handler
    application.add_handler(CommandHandler("ask", ask_command))
    
    # Fallback handler for non-command messages
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, fallback_message))

    # 4. Start the Bot
    print(f"Bot is starting with {len(KNOWLEDGE_BASE)} chunks loaded. Press Ctrl-C to stop.")
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == '__main__':
    main()