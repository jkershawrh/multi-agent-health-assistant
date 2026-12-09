# Contributing

Thanks for your interest in improving this quickstart.

## Claims first

Every factual assertion visible in the README or UI is tracked in
`tests/claim_registry.yaml`. If you add or change a claim:

1. Add or update its entry (id, value, file, line, source, verified).
2. Keep `verified: false` until you have measured evidence; set
   `verified: true` and `verified_date` only after reproducing the number.
3. Run `make audit-claims` -- unverified claims are listed, not hidden.

Performance numbers without evidence should not ship as facts.

## Local gates before you push

```bash
make test-contracts     # Stage 0: OpenAPI/AsyncAPI specs parse
make test-unit          # Stage 2: orchestrator and agent logic (mocked LLM)
make test-publication   # Stage 5: README structure, links, tags, claims
make audit-claims       # list claims still needing evidence
```

CI runs the same checks plus Helm lint and container builds. The demo
stack (`./demo.sh`) degrades to simulated responses when Ollama is not
available -- verify both paths before changing agent behavior.

## Design notes for reviewers

- The `llm-d-sc` semantic classifier is optional by design: the
  orchestrator reports `semantic_routing: inactive` and continues when it
  is absent. Keep new routing features working without it.
- Inter-agent communication goes through the A2A JSON-RPC surface and
  MCP tool calls. Please keep those contracts in sync with
  `contracts/` when changing message shapes.
- Patient data in `mcp_server.py` and generators is synthetic teaching
  data. Never add real patient data.

## Pull requests

- Keep PRs focused; describe what a learner will see change.
- New dependencies must be justified and pinned in `src/requirements.txt`.
- Never commit real credentials; use `.env.example` for placeholders.
