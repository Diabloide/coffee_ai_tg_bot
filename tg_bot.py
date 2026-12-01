import os
import json
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes
from telegram.constants import ChatAction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# --- Настройка подключения к нейросети ---
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

KNOWLEDGE_DIR = "knowledge_base"
# Модель для векторов (скачается один раз при первом запуске)
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- Глобальные переменные для хранения векторов ---
chunks = []          # Тексты кусков
chunk_embeddings = [] # Векторы кусков

# --- Загрузка и нарезка базы знаний ---
def load_and_embed_knowledge():
    global chunks, chunk_embeddings
    if not os.path.exists(KNOWLEDGE_DIR):
        print("Папка knowledge_base не найдена!")
        return

    all_texts = []
    # Собираем тексты из всех .txt файлов
    for filename in os.listdir(KNOWLEDGE_DIR):
        if filename.endswith(".txt"):
            filepath = os.path.join(KNOWLEDGE_DIR, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
                # Добавляем метку файла, чтобы понимать, откуда кусок
                all_texts.append(f"[Файл: {filename}]\n{content}")

    # Нарезаем на куски по 500 символов с перекрытием 100
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.create_documents(all_texts)
    chunks = [doc.page_content for doc in chunks]

    if not chunks:
        print("База знаний пуста.")
        return

    # Превращаем все куски в векторы
    print(f"Загружено кусков: {len(chunks)}. Создаю векторы...")
    chunk_embeddings = model.encode(chunks, convert_to_tensor=False)
    print("Векторы готовы.")

# --- Функция поиска релевантных кусков ---
def search_relevant_chunks(query, threshold=0.6):
    if len(chunk_embeddings) == 0:
        return []
    
    # Вектор вопроса
    query_embedding = model.encode([query], convert_to_tensor=False)[0]
    
    # Считаем косинусное сходство
    similarities = np.dot(chunk_embeddings, query_embedding) / (
        np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_embedding)
    )
    
    # Берем все куски, где сходство выше порога
    relevant_indices = np.where(similarities >= threshold)[0]
    
    return [chunks[i] for i in relevant_indices]

# --- Функции памяти ---
def get_history_file(user_id):
    return f"chat_memory_{user_id}.json"

def get_profile_file(user_id):
    return f"user_profile_{user_id}.json"

def load_history(user_id):
    filename = get_history_file(user_id)
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(user_id, history):
    filename = get_history_file(user_id)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

def load_profile(user_id):
    filename = get_profile_file(user_id)
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"name": None, "preferences": []}

def save_profile(user_id, profile):
    filename = get_profile_file(user_id)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

# --- Логика ответа нейросети ---
async def get_ai_response(user_text, history, profile):
    # 1. Ищем релевантные куски из базы знаний
    relevant_chunks = search_relevant_chunks(user_text, threshold=0.6)
    
    if not relevant_chunks:
        return "К сожалению, у меня нет информации по этому вопросу."

    context = "\n\n".join(relevant_chunks)

    # 2. Формируем профиль
    profile_info = ""
    if profile.get("name"):
        profile_info += f"Имя пользователя: {profile['name']}.\n"
    if profile.get("preferences"):
        profile_info += f"Предпочтения: {', '.join(profile['preferences'])}.\n"

    # 3. Собираем сообщение
    messages = [
        {"role": "system", "content": f"""Ты — ассистент кофейни «Ромашка». Твоя задача — отвечать на вопросы клиентов, используя ТОЛЬКО информацию из текста ниже.

ПРАВИЛА:
1. Отвечай на те вопросы, на которые есть ответ в тексте.
2. Если в сообщении пользователя был ОДИН вопрос и ответа на него нет — напиши: «К сожалению, у меня нет информации по этому вопросу».
3. Если в сообщении пользователя было НЕСКОЛЬКО вопросов и на некоторые из них нет ответа — напиши в конце одну фразу: «К сожалению, на остальные вопросы у меня нет информации».
4. Не придумывай факты.

{profile_info}

Найденная информация:
{context}
"""}
    ]
    messages.extend(history)
    messages.append({"role": "user", "content": user_text})

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages
        )
        return response.choices[0].message.content
    except RateLimitError:
        return "⚠️ Лимит токенов исчерпан. Попробуйте позже."
    except Exception as e:
        return f"Ошибка: {e}"

# --- Защита от двойной обработки ---
processed_messages = set()

# --- Обработчик сообщений ---
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message_id = update.message.message_id
    if message_id in processed_messages:
        return
    processed_messages.add(message_id)
    
    user_id = update.effective_user.id
    user_text = update.message.text
    history = load_history(user_id)
    profile = load_profile(user_id)

    if "меня зовут" in user_text.lower() or "мое имя" in user_text.lower():
        words = user_text.split()
        if len(words) > 2:
            name = words[-1].strip(".,!?")
            profile["name"] = name
            save_profile(user_id, profile)

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

    ai_response = await get_ai_response(user_text, history, profile)
    
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": ai_response})
    save_history(user_id, history)

    await update.message.reply_text(ai_response)
    
    if len(processed_messages) > 100:
        processed_messages.clear()

# --- Главная функция ---
def main():
    token = os.getenv("TELEGRAM_TOKEN")
    if not token:
        print("Ошибка: токен Telegram не найден в .env")
        return

    # Загружаем базу знаний и создаем векторы при старте
    print("Загрузка базы знаний и создание векторов...")
    load_and_embed_knowledge()

    app = Application.builder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    print("Бот запущен и слушает Telegram...")
    app.run_polling()

if __name__ == "__main__":
    main()