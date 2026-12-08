# chat-bot

A simple command-line chatbot ("Nova") built with Python. It uses the
[Groq](https://groq.com) API (OpenAI-compatible) and the `openai/gpt-oss-20b` model.

## Features

- Streams the bot's answer word by word in the terminal
- Keeps conversation history, so the bot remembers context
- Limits each question to 10 tokens (counted with the Llama 3.1 tokenizer)
- Every 5 questions, summarizes older messages to save tokens
- Trims history to keep only the most recent messages
- Shows total tokens used and estimated cost when you quit

## Requirements

- Python 3.14
- [pipenv](https://pipenv.pypa.io)
- A Groq API key: https://console.groq.com/keys
- A Hugging Face token: https://huggingface.co/settings/tokens

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/MendritMorina/chat-bot.git
   cd chat-bot
   ```

2. Install the dependencies:
   ```bash
   py -m pipenv install
   ```

3. Create your `.env` file from the example and add your keys:
   ```bash
   cp .env.example .env
   ```

## Run

```bash
py -m pipenv run python chat_bot.py
```

Type your question and press Enter. Type `q` to quit and see the token report.

> On macOS/Linux use `python3 -m pipenv` instead of `py -m pipenv`.
