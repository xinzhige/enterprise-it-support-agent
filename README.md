# IT Support Agent Demo

Small full-stack AI application that simulates an enterprise assistant similar to Moveworks for internal employee support.

It uses:

- Python
- Gradio for the chat UI
- PydanticAI for intent classification, tool calling, and typed outputs
- OpenAI for the LLM layer
- A lightweight in-memory knowledge base for retrieval

## Project Overview

The app accepts employee questions, classifies the request, retrieves relevant internal documentation, optionally calls a mock enterprise workflow tool, and returns a grounded answer.

Supported intents:

- `IT_support`
- `HR_policy`
- `Finance`

Supported tools:

- `reset_password(user_id)`
- `create_ticket(issue_type, description)`
- `check_system_status(system_name)`

## Architecture Diagram

```text
User
  |
  v
Gradio ChatInterface (app.py)
  |
  v
Agent Orchestrator (agent.py)
  |
  +--> Intent Classifier Agent -> IntentPrediction
  |
  +--> Knowledge Retrieval -> top matching mock documents
  |
  +--> Support Agent (PydanticAI)
          |
          +--> reset_password(...)
          +--> create_ticket(...)
          +--> check_system_status(...)
  |
  v
FinalResponse + debug trace
```

## Project Structure

```text
app.py
agent.py
tools.py
knowledge_base.py
models.py
eval.py
data/eval_dataset.json
README.md
pyproject.toml
```

## Setup

PydanticAI currently requires Python 3.10+, so use Python 3.10 or newer for this project.

Create the environment and install dependencies with `uv`:

```bash
uv sync
```

Put your OpenAI API key in `.env`:

```bash
OPENAI_API_KEY="your_api_key"
```

Optional model override in the same `.env` file:

```bash
OPENAI_MODEL="openai:gpt-5.4-mini"
```

If you want `uv` to manage the interpreter too, one simple flow is:

```bash
uv python install 3.11
uv venv --python 3.11
uv sync
```

The app loads `.env` automatically via `python-dotenv`, so you do not need to run `export ...` each time for local development.

## Important Model Note

This project is configured to use `openai:gpt-5.4-mini` by default. If your account exposes a different alias, you can override it with `OPENAI_MODEL`.

Sources:

- [OpenAI GPT-5 mini model docs](https://platform.openai.com/docs/models/gpt-5-mini)
- [PydanticAI OpenAI model setup](https://ai.pydantic.dev/models/openai/)

## Run The App

```bash
uv run python app.py
```

Then open the local Gradio URL in your browser.

## Example Queries

- `I can't access VPN from home.`
- `Please reset the password for user E10234.`
- `Is email down right now?`
- `What is the PTO policy?`
- `How soon do I need to submit expense receipts?`

## Evaluation

The evaluation dataset contains 24 labeled examples with:

- `user_query`
- `expected_intent`
- `expected_action`

Run:

```bash
uv run python eval.py
```

Metrics printed:

- intent classification accuracy
- task success rate

### Example Evaluation Output

```text
Evaluation Summary
Intent classification accuracy: 91.7%
Task success rate: 87.5%
```

These numbers are sample output for documentation. Actual metrics will vary by model behavior and prompt sensitivity.

## Logging And Explainability

The app logs:

- predicted intent
- retrieved document titles
- selected tool
- tool result
- token usage when available

This makes it easier to inspect why the agent answered a certain way.

## Design Decisions And Tradeoffs

- Retrieval is a simple keyword-overlap ranker instead of embeddings to keep the demo deployable on basic Python hosting.
- External systems are mocked to make tool calling deterministic and safe.
- Intent classification is isolated into its own typed agent to keep evaluation straightforward.
- The final support response is structured with Pydantic for traceability and easier downstream testing.
- A heuristic fallback classifier is included so the code still degrades gracefully if model access fails during local setup.

## Failure Cases

- If the user asks for a password reset without a `user_id`, the agent should ask for more detail instead of calling the tool.
- Retrieval is intentionally simple, so ambiguous phrasing may surface weaker documents.
- Tool choice can still vary between runs because the support agent is LLM-driven.
