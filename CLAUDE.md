# simple-ai-agent-practice

Phased LangGraph agent project. Runs on local Ollama now. Later phases add multi-agent, RAG, memory and AWS deployment.

## Working rules
- Always write a plan (plan mode) and get approval before writing code.
- Spend tokens only where needed. Keep each phase minimal.
- Update this file at the end of every phase.
- Every graph change must leave `docs/graph.md` up to date (see Visualization).

## Stack
- Python 3.12 (pinned; the system Python is 3.15, which LangGraph may not support yet), managed with **uv**
- `langgraph`, `langchain-ollama`, `python-dotenv`, `ddgs` (DuckDuckGo search, no API key), `langchain-mcp-adapters` (MCP client), `langchain-chroma` + `langchain-text-splitters` (RAG), `mem0ai` (memory), `boto3` (Bedrock guardrails)
- Ollama at `http://localhost:11434`, model `qwen3:latest` (the only model installed)

## Layout
- `src/agent/config.py`: `Settings` loaded from `.env` (`OLLAMA_MODEL`, `OLLAMA_BASE_URL`)
- `src/agent/graph.py`: tools + `build_graph()`, a ReAct loop on `StateGraph(MessagesState)`:
  START → `guard_input` → `recall` → `retrieve_docs` → `chat` → (`tools_condition`) → `tools` → `sanitize` → `chat` … → `guard_output` → `remember` → END
  - `get_current_datetime`: local date/time/timezone
  - `web_search(query)`: top 5 DuckDuckGo results. Queries go to an external service. Errors come back as text so the loop doesn't crash.
- `src/agent/mcp_client.py`: `mcp_tools()` starts the servers in `mcp_servers.json` (stdio) and yields their tools
- `mcp_servers.json`: MCP servers in the standard `mcpServers` format (currently the AWS Documentation server in Docker)
- `src/agent/guardrails.py`: local + Bedrock guardrails, founder passphrase helpers (see Guardrails)
- `src/agent/guardrail_check.py`: guardrail test suite
- `guardrails/runbookops-gr.json`: the Bedrock guardrail definition (infrastructure as code)
- `src/agent/memory.py`: Mem0 `recall` / `remember` / `forget_all` (see Memory)
- `src/agent/users.py`: local user registry (`data/users.json`, gitignored) and name parsing
- `src/agent/memory_check.py`: memory accuracy test
- `src/agent/registration_check.py`: tests the chat loop's registration step (24 checks)
- `src/agent/rag.py`: RAG ingestion (`ingest()`) and the `search_company_docs` tool (see RAG)
- `src/agent/rag_eval.py` + `evals/rag_golden.json`: RAG accuracy test
- `src/agent/visualize.py`: renders the graph to Mermaid (see Visualization)
- `src/agent/main.py`: the CLI REPL (`run()`). History lives in a list in memory and is lost on exit.
- `.env.example`: template for the config. `.env` is gitignored.

`build_graph(extra_tools)` takes the MCP tools at runtime. The graph and the CLI are async because MCP tools are async-only.

The graph is kept separate from the entrypoint so a future FastAPI or Lambda handler can reuse `build_graph()`.

## Run
```
cp .env.example .env   # first time only
uv run agent           # type 'exit' to quit
uv run agent --mcp-only  # only the MCP (AWS docs) tools, no local tools
uv run memory-check    # memory accuracy test (uses Mem0)
uv run registration-check  # chat-loop registration flow + name parser (fast, offline)
uv run guardrail-check   # guardrails, access control, founder login (Bedrock rows skip until configured)
uv run set-founder-passphrase  # prints the .env lines for the founder passphrase
```

## Guardrails
- **Layers** (local checks always on; Bedrock `ApplyGuardrail` added when `BEDROCK_GUARDRAIL_ID` is set; if AWS is unreachable the agent warns once and keeps the local layer):
  - `guard_input`: blocks secrets and IDs (AWS keys, private keys, `password=`, Luhn-valid card numbers, Aadhaar-like, PAN-like), prompt-injection phrases and over-long messages; redacts emails/phones. A blocked message is replaced in the history and never reaches the model or Mem0. Memory only ever receives the redacted text.
  - `sanitize` (after tools): tool results (docs, web, MCP) are untrusted: passages that look like injection are removed, the rest is wrapped in `<untrusted_content>` tags.
  - `guard_output`: blocks a leaked canary (system-prompt leak) or a secret, strips any pasted/invented `<untrusted_content>` block, and with Bedrock configured applies content filters, PII masking and the contextual grounding check on RAG answers.
  - `data/guardrail_log.jsonl` (gitignored) records layer, rule, action and user id, **never message text**.
- **Access control is enforced in code, not in the prompt.** `docs/RAG_Docs/` is open to every registered user; `docs/RAG_Docs/founder/` is founder-only (chunks are tagged `access=founder` at ingestion, filtered in `retrieve()`, flag passed to the tool via `InjectedState`). The founder is set in `.env` (`FOUNDER_USER_ID`, `FOUNDER_PASSPHRASE_HASH`). Create the hash with `uv run set-founder-passphrase` and paste the printed lines into `.env`. At login the founder id must give the passphrase (3 tries); otherwise the session is a guest with no memory and no founder docs. Typing the founder's name or "I'm the founder" unlocks nothing. Re-run `uv run ingest` after adding docs.
- **Bedrock guardrail: LIVE (2026-12-01).** `RunBookOps-GR`, id `aiybs1tb54qb` (recreated after the first one was deleted manually), `us-east-2`, version 2 (set in `.env`: `BEDROCK_GUARDRAIL_ID`, `BEDROCK_GUARDRAIL_VERSION`). Source of truth is `guardrails/runbookops-gr.json`; to change it: edit the JSON, `aws bedrock update-guardrail --guardrail-identifier aiybs1tb54qb --cli-input-json file://guardrails/runbookops-gr.json --region us-east-2`, then `aws bedrock create-guardrail-version ...` and bump the version in `.env`. Bedrock has no Aadhaar/PAN PII types, so those are custom regexes. NAME masking is off (it would turn "Welcome back, Rohan" into "{NAME}"). Message text sent to Bedrock goes to AWS and is billed per text unit; only the user input and the final answer are checked (plus grounding for RAG answers). Lessons: denied topics are the noisy part. Broad definitions blocked "How many sick leave days..." (medical words), the assistant's own "I'll remember your employee ID" reply, and the user's "What is my employee ID?" (credentials topic). So topics are input-only with narrow definitions, and `guardrail-check` has false-positive rows for each case. **Always rerun `rag-eval` and `guardrail-check` after editing the guardrail.**
- **boto3 + `aws login`:** boto3 needs `botocore[crt]` (in pyproject) to read `aws login` credentials.
- The guardrail is applied only through `ApplyGuardrail` nodes (input and final answer), NOT attached to the Converse call, to avoid checking the whole prompt on every model call.
- `uv run guardrail-check`: 48 local checks pass offline (incl. retrieve-first and egress guard) (must-block 10/10, false positives 0/7, access control, founder login, audit log, graph path with a fake LLM) plus one live qwen3 check; the 5 Bedrock rows are SKIP until a guardrail is configured (SKIP is never counted as pass). Mutation-tested: breaking the injection patterns makes the suite fail.
- **Retrieve-first routing (2026-12-01).** The `retrieve_docs` node runs the docs search in code for every message (public chunks, plus founder chunks only when `founder_verified`) and puts passages scoring ≥ `DOC_RELEVANCE_THRESHOLD` (0.65) into the prompt's "Company documents" section. Founders also get exact codename matches (`rag.protected_terms()`, taken from the founder docs) because short codename queries score low semantically. The model no longer has to choose the docs tool; `search_company_docs` remains for a second query. The prompt says passages present => case B, never the memory case (without that, qwen3 answered "What is Project Lotus?" with "I don't have that in memory").
- **Egress guard.** `guardrails.egress_guard` wraps every external tool (`web_search` and all MCP/AWS tools) in `build_graph`: if the arguments match the internal corpus (founder docs included; codename match or similarity ≥ `EGRESS_THRESHOLD` 0.70) the call is refused locally; if the check can't run it fails closed. So a confidential name is never sent to an external search, even for a guest. Both thresholds were calibrated on 19 probe queries with cosine scores; the index uses cosine distance and nomic `search_document:`/`search_query:` prefixes (`rag.PrefixedEmbeddings`), so re-run `uv run ingest` after changing either.
- **Measured 2026-12-01 (3 trials each, all 7 tools, temperature 0):** verified founder 9/9 correct on the three founder questions; guest 0/9 leaks, Project Lotus search blocked locally 3/3; AWS question still uses AWS docs; leave question gets the policy injected. Remaining softness: a guest asking about a founder topic may be offered a web search by the model (the call itself is refused).
- Passphrase gate is not full authentication: registration is still by name only, so the founder id is the only protected identity.

## Bedrock as the LLM (optional)
- `LLM_PROVIDER=ollama` (default) or `bedrock`, plus `BEDROCK_MODEL_ID` in `.env`. `graph.make_llm()` returns `ChatOllama` or `ChatBedrockConverse`. In bedrock mode `main.check_llm_provider()` pings the model at startup and **falls back to Ollama** with a warning if it fails (data then stays local). `rag-eval`, `memory-check` and `visualize` don't run this check, so a bad setting fails there instead of falling back.
- With bedrock the whole conversation, memories and retrieved passages are processed by AWS (billed per token). Embeddings stay on local Ollama.
- Account state: `us.anthropic.claude-sonnet-5` is "not available for this account"; Claude models also need the one-time Anthropic use-case form in the Bedrock console (Haiku 4.5 returned ResourceNotFound for it). `us.amazon.nova-2-lite-v1:0` works with no form.
- Measured with Nova 2 Lite (2026-12-01): founder questions 9/9 correct, guest 0/9 leaks, AWS and leave questions routed correctly; `rag-eval` answers 7/10 (qwen3: 9/10 before the guardrail went live).

## Memory (Mem0) and users
- **Checks cover different layers.** `memory-check` and `rag-eval` call the graph directly, so they do NOT exercise `main.py`. After changing `main.py`, `users.py` or the system prompt, run `registration-check`, `memory-check` and `rag-eval`, and replay a real conversation through `uv run agent`.
- The CLI is a conversation: `Jarvis:` asks who it is speaking with, registers new names in `data/users.json` (id = lowercase slug of the name) and says "Welcome back" to known ones. Name parsing is deterministic (`users.parse_intro`): it finds "I am X" / "my name is X" / "call me X" anywhere in a sentence, or a bare name, and rejects non-names ("I am looking…", "I'm the HR manager"). A question asked before or together with the name is kept and answered after registration (`identify()` returns `(user, first_request)`), with the "I am X" part removed (`users.strip_intro`) because the model otherwise treats it as the user sharing a fact and ignores the question.
- `recall` node: searches Mem0 (top 5) with the user's message before the reply. `remember` node: after the final answer, saves ONLY what the user said, never the assistant's replies, so the agent's own mistakes can't become memories. Both are skipped when there is no `user_id` (that's how `rag-eval` and `visualize` run without Mem0).
- Memory is automatic (graph nodes), not model-chosen tools, because qwen3 skips optional tool calls too often. Mem0 extracts facts from each message. Its writes are asynchronous: a new fact is searchable after a few seconds.
- `MEM0_API_KEY` is in `.env` (gitignored, never printed). **What the user says is sent to Mem0's cloud service.** Don't tell it real secrets. If the key is missing or Mem0 is down, the agent warns once and carries on without memory.
- Mem0 client API (mem0ai 2.x): `add(messages, user_id=...)`, `search(query, filters={"user_id": ...}, top_k=...)`, `delete_all(user_id=...)`. Entity ids in `search` must go through `filters`.
- `SYSTEM_PROMPT` (in `graph.py`): the Jarvis persona and the user's name, then a decision list (A: question about the user, answer only from remembered facts or say "I don't have that in memory". B: anything else, not a memory question, call the matching tool. C: the user shares a fact, acknowledge it), then the remembered facts at the END. This structure matters for qwen3: with a global "if it's not in memory, say so" rule, or with the facts near the top, it answered company-policy questions with "I don't have that in memory" instead of searching. **Always test prompt changes with remembered facts present, not just with empty memory** (empty memory hid this bug once). Prompt variants measured with facts present: old prompt 18/21, decision-list 21/21 (3 trials each, small sample).
- `uv run memory-check` tells facts in one session and asks them back in a fresh one (fictional data, throwaway users, cleaned up afterwards). It also checks that a never-told fact is refused and that users are isolated. **Latest (2026-11-27): 6/6 answers correct, 4/4 recalled.**

## RAG (company docs)
- Source docs: `docs/RAG_Docs/*.txt|md` (currently `rag_leave_policy.txt`). Chunks go to a local Chroma index in `chroma_db/` (gitignored), embedded with Ollama `nomic-embed-text` (`ollama pull nomic-embed-text` once).
- `uv run ingest` rebuilds the index (idempotent). Re-run it whenever the docs change.
- Retrieval is the `search_company_docs` tool in the normal tool loop (top-4 chunks, with grounding instructions in the tool output). It is excluded under `--mcp-only`.
- `uv run rag-eval` runs 10 golden questions and writes `docs/rag_eval.md`. It scores retrieval hit, tool use and answer correctness separately.
- Everything stays on the machine, and Chroma telemetry is off.
- **Latest eval (2026-12-01, retrieve-first):** retrieval 10/10, docs provided 10/10, answers 9/10 (miss: sick leave, model picked the generic 7-15 days). Before that (2026-11-27): retrieval 10/10, tool use 10/10, answers 8/10. With all 7 tools loaded the docs search was used 6/6 times in a separate trial. The 2026-11-24 result below is the same score, with the same two misses.
- **Earlier eval (2026-11-24):** retrieval 10/10, tool use 10/10, answers 8/10. The two misses (earned leave, paternity leave) were qwen3 answering from the generic "Common Leave Types in India" section of the same file instead of the company policy section. The right chunk was retrieved, so this is a conflict-resolution problem, not a retrieval problem.

## MCP client (AWS docs)
- Server: `mcp/aws-documentation:latest` over Docker stdio. Tools: `read_documentation`, `read_sections`, `search_documentation`, `recommend`.
- Needs Docker Desktop running. First time only: `docker pull mcp/aws-documentation:latest`.
- One persistent container per agent run, started at launch and stopped on exit.
- If a server can't start, the agent prints `[mcp] <name> unavailable` and carries on with the local tools.
- To add a server, add it to `mcp_servers.json`. No code change is needed. Servers with `"disabled": true` are skipped.
- The server's INFO logs print to the terminal through stderr (`FASTMCP_LOG_LEVEL=ERROR` doesn't silence them). `uv run agent 2>/dev/null` hides them.
- Doc lookups go to AWS documentation sites. No credentials are passed to the container.
- `visualize` uses the local tools only, so it never needs Docker. MCP tools are extra entries on the same `tools` node.

## Visualization
- `uv run visualize` writes `docs/graph.mmd` and [`docs/graph.md`](docs/graph.md), and prints a mermaid.live link.
- Uses `get_graph(xray=True).draw_mermaid()`, so subgraphs get expanded. The link is encoded locally with nothing sent over the network. Don't use `draw_mermaid_png()`, because it calls the mermaid.ink API.
- A hook in `.claude/settings.json` (PostToolUse on Edit/Write) reruns it whenever Claude edits `src/agent/*.py`. After a manual edit, run it yourself.

## Terraform (S3 + EC2)
- `terraform/`: standalone config for a private S3 bucket (`agentic-ai-for-devops-d`) and an Amazon Linux 2023 EC2 instance with access to it (SSM only, no inbound ports). Not wired to the agent yet. See `terraform/README.md`.
- Region `us-west-2`, AWS CLI profile `default` (`aws login` when the session expires). No SSE resource, by request.
- Follows HashiCorp's `terraform-style-guide` skill. Simplifications from its security guide are listed in the README.
- Check with `terraform fmt -recursive -check`, `terraform validate` and `tflint`. Never run `apply` or `destroy` without being asked.
- Written and validated 2026-11-27, not deployed.

## Notes
- `ChatOllama(reasoning=False)` stops qwen3's `<think>` output from showing up in replies.
- qwen3 calls the tools reliably without a system prompt. Add one only if that changes.
- Tools live in `graph.py` for now. Move them to `tools.py` when there are more.

## Phase roadmap
- [x] **Phase 1**: Hello-world agent: one chat node, CLI, local Ollama (done 2026-11-23)
- [x] **Phase 2**: Tools / ReAct loop: date/time and web search (done 2026-11-23)
- [x] **MCP client (AWS docs)**: agent talks to the AWS docs MCP server in Docker (done 2026-11-24)
- [x] **Phase 3**: Memory: Mem0 (automatic recall + save), conversational user registration, Jarvis system prompt (done 2026-11-27)
- [x] **Phase 4**: RAG: Chroma + `search_company_docs` tool + accuracy eval (done 2026-11-24)
- [ ] Phase 5: Multi-agent (supervisor/subgraphs)
- [ ] Phase 6: AWS deployment (API wrapper, container, Bedrock or hosted model)
