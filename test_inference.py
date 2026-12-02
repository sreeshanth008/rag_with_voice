import json
import urllib.error
import urllib.request

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
AVAILABLE_MODELS = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]


def chatbot(prompt, api_key):
    messages = [
        {"role": "system", "content": "You are a helpful, knowledgeable, and intelligent assistant."},
        {"role": "user", "content": prompt},
    ]

    last_error = None
    for model_name in AVAILABLE_MODELS:
        payload = json.dumps({
            "model": model_name,
            "messages": messages,
            "max_tokens": 500,
            "temperature": 0.2,
        }).encode("utf-8")

        req = urllib.request.Request(
            GROQ_API_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            last_error = f"HTTP {e.code}: {body}"
            continue
        except Exception as e:
            last_error = repr(e)
            continue

    return (
        "Groq inference error: Could not complete inference call.\n"
        f"Details: {last_error}"
    )
