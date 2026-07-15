import os
from dotenv import load_dotenv

load_dotenv()

key = os.environ.get("GROQ_API_KEY")

print("=" * 50)
print("Key found:", bool(key))
print("Key prefix:", key[:8] if key else "NONE")
print("Key length:", len(key) if key else 0)
print("=" * 50)

if not key:
    print("No key loaded at all — check your .env file location and contents.")
    exit()

from groq import Groq

client = Groq(api_key=key)

try:
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Say hello in one word."}],
    )
    print("SUCCESS. Model replied:", response.choices[0].message.content)
except Exception as e:
    print("FAILED.")
    print(type(e).__name__, ":", e)
