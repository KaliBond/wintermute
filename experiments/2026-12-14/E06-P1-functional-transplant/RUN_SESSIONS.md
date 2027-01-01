# E06-P1: running the six scoring sessions

Two prompt files, each sent once to each of three providers in a fresh chat (no memory, no custom instructions, no other files, web search off where it can be turned off):

| Session | Prompt file | Save the reply as |
|---|---|---|
| ChatGPT (OpenAI) | set1_prompt.txt | openai__A.txt |
| Gemini (Google) | set1_prompt.txt | google__A.txt |
| Grok (xAI) | set1_prompt.txt | xai__A.txt |
| ChatGPT (OpenAI), new chat | set2_prompt.txt | openai__B.txt |
| Gemini (Google), new chat | set2_prompt.txt | google__B.txt |
| Grok (xAI), new chat | set2_prompt.txt | xai__B.txt |

- Paste the whole prompt file as the first and only message. Don't add anything else.
- Save each reply exactly as returned, with nothing changed, into the project folder under e06_responses/. Note the model name shown and the time.
- If a reply is cut off or not in the line format, one follow-up is allowed, with these words only: "Please repeat your answers in the requested line format, without changing any answer." Save both replies in the same file.
- Don't rerun a session because of how it answered.

The prompt files are in the project folder under e06_sealed/packets/. The answer key stays sealed until all six reply hashes are recorded.
