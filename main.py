import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from openai import OpenAI

# Load environment variables from .env
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Check that API keys are present
if not HF_TOKEN or not OPENAI_API_KEY:
    raise ValueError("❌ Missing API keys. Please check your .env file.")

# Initialize API clients
hf_client = InferenceClient(token=HF_TOKEN)
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# === 1. TEXT SUMMARIZATION (Hugging Face) ===
def summarize_text(text):
    print("\n🧩 Summarizing text using Hugging Face...")
    try:
        response = hf_client.text_generation(
            model="facebook/bart-large-cnn",
            inputs=f"Summarize this text:\n{text[:2000]}",
            max_new_tokens=200,
        )
        return response.generated_text.strip()
    except Exception as e:
        return f"Error during summarization: {e}"

# === 2. KEYWORD GENERATION (OpenAI) ===
def generate_keywords(text, count=5):
    print("\n🔑 Generating keywords using OpenAI...")
    prompt = f"Extract {count} descriptive and relevant keywords from this text:\n{text}"
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Error during keyword generation: {e}"

# === 3. QUIZ GENERATION (OpenAI) ===
def generate_quiz(text):
    print("\n🧠 Generating quiz questions using OpenAI...")
    prompt = f"""
    Create 3 multiple-choice quiz questions (each with 4 options and one correct answer)
    based on this text:
    {text[:1500]}
    """
    try:
        completion = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Error during quiz generation: {e}"

# === MAIN PROGRAM ===
def main():
    try:
        file_path = "input.txt"
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        print("\n--- 📘 Loaded text ---")
        print(text[:200] + "...\n")

        summary = summarize_text(text)
        print("\n--- ✂️ Summary ---")
        print(summary)

        count = int(input("\nHow many keywords would you like to extract? ➤ "))
        keywords = generate_keywords(summary, count)
        print("\n--- 🔑 Keywords ---")
        print(keywords)

        quiz = generate_quiz(summary)
        print("\n--- 🧠 Quiz ---")
        print(quiz)

    except FileNotFoundError:
        print("❌ File 'input.txt' not found. Please create it and add text.")
    except ValueError:
        print("❌ Please enter a valid number for the keyword count.")
    except Exception as e:
        print(f"⚠️ An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
