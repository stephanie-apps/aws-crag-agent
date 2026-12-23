# AWS EC2 Corrective RAG (C-RAG) Agent 
                          

## Overview
An asynchronous DevOps AI Agent specialized in AWS EC2 infrastructure provisioning and error diagnosis.

##  System Architecture
```mermaid
graph TD
    %% Styles 
    classDef boundary fill:#f9f9f9,stroke:#333,stroke-width:2px,stroke-dasharray: 5 5,color:#000;
classDef nodeStyle fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
classDef gateStyle fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000;
classDef toolStyle fill:#ede7f6,stroke:#5e35b1,stroke-width:2px,color:#000;
classDef errStyle fill:#ffe6e6,stroke:#ff0000,stroke-width:2px,color:#000;
classDef secureStyle fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#000;

    User([User Prompt]) --> Node1[Input Guardrails]:::secureStyle
    Node1 --> Router1{Pass?}:::gateStyle
    Router1 -- Yes --> Node2[Intent Classifier]:::nodeStyle
    Router1 -- No --> Node9
    
    Node2--> Router2{Route Intent?}:::gateStyle
    Router2 -- GENERAL --> Node6[Synthesizer Generator]:::nodeStyle
    Router2 -- DIAGNOSTIC --> Node3[Query Rewriter]:::nodeStyle
    Router2 -- PROVISIONING --> Node5[Code Generator]:::nodeStyle
    Router2 -- OUT OF SCOPE --> Node9([200 OK Hard coded Response]):::secureStyle
    
    Node3 --> Node4[Tool: Hybrid Search RAG ]:::toolStyle
    Node4 --> Router3{Context Found?}:::gateStyle
    Router3 -- No --> ToolWeb[Tool: Tavily Web Search]:::toolStyle
    Router3 -- Yes --> Router4{Check Intent?}:::gateStyle
    ToolWeb --> Router4 
    
    Router4 -- DIAGNOSTIC --> Node6
    Router4 -- PROVISIONING --> Node5
    
    Node5 --> Node7["Tool: Code Validator (LocalStack Sandbox)"]:::toolStyle
    Node7 --> Router5{Exit Code == 0?}:::gateStyle
    Router5 -- Yes --> Node6
    Router5 -- No: Under Max Retries --> Node4
    Router5 -- No: Exhausted Limits --> EndFail([400 Failure Payload Response]):::errStyle
    
        
    Node6 --> Node8[Output Guardrails]:::secureStyle
    Node8 --> Router6{Pass?}:::gateStyle
    Router6 -- Yes --> EndSuccess([200 OK Response]):::secureStyle
    Router6 -- No: Under Max Retries --> Node6
    Router6 -- No: Exhausted Limits --> EndFail
```
  

## Tech Stack
* **Language:** Python 3.12+
* **API:** FastAPI, Pydantic v2, Alembic, SQLAlchemy v2, Uvicorn
* **Data Layer:** PostgreSQL with PGVector 
* **AI Orchestration:** LangChain, LangGraph, LlamaIndex, Groq, BAAI/bge-small-en-v1.5
* **Observability**: LangSmith, Structlog 
* **Evaluation**: DeepEval, Pytest
* **DevOps:** Docker, Docker-Compose, GitHub Actions, LocalStack Engine



## Key Features 
*   **AWS EC2 Code Provisioning:** Generates Terraform HCL from natural language prompts.
*   **Sandboxed Code Validation:** Generated Terraform code is verified asynchronously within an isolated temporary environment through a multi-stage pipeline, feeding any detected errors back into the generation loop for automated self-correction within retry limits:
    * `terraform init` and `terraform validate` for HCL syntax and AWS provider v5 schema verification
    * **Checkov** static security and compliance policy scans
    * `terraform test` with AWS mock_provider for credential-free plan simulation without external cloud dependencies
*   **Bounded Retry Logic:** Self-correction loops for code generation and output guardrail checks are capped at a maximum retry count, failing gracefully rather than looping indefinitely. 
*   **Intent Classifier:** Classifies user intent to optimize downstream token costs and minimize latency.
*   **Scope Guardrail:** Out-of-scope queries are routed to a hardcoded response before reaching any LLM call, reducing unnecessary token usage and latency on requests the agent isn't designed to handle. 
*   **Hybrid Search Vector & Keyword Pipeline:** A dual-retrieval strategy combining semantic embeddings (Dense) with exact keyword matching (Sparse / BM25) to eliminate retrieval gaps. 
*   **Incremental Indexing Document Pipeline:** An ingestion pipeline that tracks ingested documents, avoiding redundant document processing and updating the vector database only when new content is available. 
*   **Input & Output Guardrails:** Ingestion and generation safety nets engineered to enforce data privacy, screen for bias, block prompt injection attempts and block toxic outputs before they reach the user. 
*   **Chainlit UI Frontend:** A streamlined streaming user interface providing real-time visual progress updates of the graph execution alongside interactive source citations. 
*   **Token Streaming:** Real time response streaming using Server-Sent Events (SSE) to achieve minimal Time-to-First-Token (TTFT) and perceived latency.
*   **LLM Client & Prompt Caching:** Caches initialized chat model instances and prompt configurations by their provider, model, and parameter signatures, eliminating redundant HTTP connections and disk lookups across agent runs.
*   **Corrective RAG (C-RAG) Architecture:** A self-corrective loop that evaluates retrieved document relevance and triggers a web-search fallback if the retrieved documents are deemed insufficient. 
  

### RAG Pipeline & Retrieval Configuration
* **Chunking Strategy:** Sentence-based splitting (1,000-token chunks, 150-token overlap) to preserve semantic boundaries across technical AWS documentation.
* **Embedding Model:** BAAI/bge-small-en-v1.5
* **Retrieval Strategy:** Hybrid Search (Semantic with Sparse search) to capture both conceptual queries and exact EC2 error codes.
* **Reranking for C-RAG Architecture:** Cross-Encoder Reranker with similarity score cutoff post-processor to trigger web search fallback when no documents meet the threshold score.


### Security
* Rate Limiting
* CORS and Trusted Hosts verification 

## Pending Features [In Progress]
*   **Background Conversation Summarization:** Monitors message history against an approximate token threshold and triggers a non-blocking background task to compress older messages into a concise technical summary while retaining recent context, to minimize context-window without increasing latency.
*   **Comprehensive Evaluation & Telemetry Suite:** Tracks end-to-end latency, latency per node, and model-level token usage across agent runs, separating valid provisioning workflows from guardrail rejections to benchmark speed, cost, and accuracy.


<!-- EVAL_BENCHMARKS_START -->

<!-- EVAL_BENCHMARKS_END -->



## Quick Start (Local Deployment)

### Prerequisites
* Docker and Docker-Compose installed.
* Active API keys for Tavily and Groq.


### Running the Service 
1. Clone the repository and navigate to the folder:
   ```bash
   git clone https://github.com/stephanie-apps/aws-crag-agent 
   cd aws-crag-agent
   ```

2. Rename the `.env.example` file in the root directory to `.env` and populate with your values
   ```bash
   cp .env.example .env
   ```

3. Start the API, PostgreSQL database and Chainlit interface:
   ```bash
   docker compose up --build
   ```
   
4. Run migrations
   ```bash
   docker compose exec api uv run alembic upgrade head
   ```

5. - Access API Docs (Swagger) at `http://localhost:8000/docs`
   - Chainlit User Interface at `http://localhost:8000/chat`


## License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see the [LICENSE](LICENSE) file for details.

