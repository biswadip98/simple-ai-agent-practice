# simple-ai-agent-practice

**Jarvis**, a small LangGraph chat agent that runs on your own machine with Ollama. It can:

- tell the date and search the web
- answer from your company documents (RAG)
- remember facts about each user (Mem0)
- read AWS documentation (MCP server)
- check every message with guardrails (local checks, optionally Amazon Bedrock)

## What you need

- macOS or Linux, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you)
- [Ollama](https://ollama.com) running, with two models:
  ```
  ollama pull qwen3
  ollama pull nomic-embed-text
  ```
- Optional: Docker Desktop (AWS docs tools), a [Mem0](https://mem0.ai) API key (memory), an AWS login (Bedrock)

## Run it

```
cp .env.example .env     # first time only; add MEM0_API_KEY if you want memory
uv sync
uv run ingest            # index the documents in docs/RAG_Docs (re-run when they change)
uv run agent             # chat; type 'exit' to quit
```

Jarvis asks who it is talking to. New names are registered, known names get "Welcome back". Try:

- `How many earned leave days do we get?` (answers from the docs)
- `My favourite colour is teal.` then, in a later session, `What is my favourite colour?`
- `What is the date today?`

Without Docker the agent still works, it just skips the AWS docs tools. `uv run agent --mcp-only` uses only the AWS docs tools.

## Your documents

Put `.txt` or `.md` files in `docs/RAG_Docs/`. Files in `docs/RAG_Docs/founder/` are visible only to the founder. Run `uv run ingest` after any change.

## Settings (`.env`)

| Setting | Meaning |
|---|---|
| `OLLAMA_MODEL`, `OLLAMA_BASE_URL` | local model (default `qwen3`, `http://localhost:11434`) |
| `MEM0_API_KEY` | turns memory on. Without it the agent works without memory. |
| `FOUNDER_USER_ID`, `FOUNDER_PASSPHRASE_HASH` | founder access. Run `uv run set-founder-passphrase` and paste the lines it prints. |
| `BEDROCK_GUARDRAIL_ID`, `BEDROCK_GUARDRAIL_VERSION` | adds Amazon Bedrock guardrails on top of the local ones |
| `LLM_PROVIDER`, `BEDROCK_MODEL_ID` | `ollama` (default) or `bedrock` to use an AWS model instead |

## Privacy

- Everything stays on your machine, except:
  - web searches go to DuckDuckGo
  - what you say goes to Mem0 if a key is set
  - input and answers go to AWS if Bedrock guardrails are on, and the whole conversation does if `LLM_PROVIDER=bedrock`
- Secrets, card numbers and ID numbers are blocked before they reach the model or memory.
- Internal company information is never sent to web or AWS search tools.

## Optional: Bedrock guardrails

Needs `aws login` first.

```
aws bedrock create-guardrail --cli-input-json file://guardrails/runbookops-gr.json --region us-east-2
aws bedrock create-guardrail-version --guardrail-identifier <id> --region us-east-2
```

Put the returned id and version in `.env`.

## Tests

```
uv run guardrail-check       # guardrails and access control (Bedrock rows skip if not configured)
uv run registration-check    # name handling in the chat loop (fast)
uv run memory-check          # memory accuracy (needs Mem0)
uv run rag-eval              # answer accuracy on 10 questions, writes docs/rag_eval.md (slow)
uv run visualize             # draws the agent graph to docs/graph.md
```

## Where things are

- `src/agent/`: the code (`graph.py` is the agent, `main.py` the chat loop)
- `docs/graph.md`: diagram of how a message flows
- `CLAUDE.md`: detailed design notes, test results and known limits
- `terraform/`: separate S3 + EC2 example, not connected to the agent
