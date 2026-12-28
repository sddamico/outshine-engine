# Features of Claude Code

What works when Claude Code 2.1.358 runs on Outshine. "Recorded" features are in `tests/fixtures/claude_code.json`: the engine's tests check that it accepts each of their requests, and that no field in them is new. "Live" ones were used with the model on 2026-12-28.

| Feature | Status | Checked |
| --- | --- | --- |
| Tools, streaming, sessions, `--resume` | Works | Recorded, live |
| Effort `low` to `max` | Works. `max` is the model's `xhigh` | Recorded |
| Images and PDFs with Read | Works. Glimmer sees a PDF as pictures of its pages | Recorded, live |
| ToolSearch | Works. Set `ENABLE_TOOL_SEARCH=true`, as Claude Code turns it off for other servers | Recorded, live |
| MCP servers, skills, hooks, background commands | Works | Live |
| `--json-schema` | Works | Recorded, live |
| Subagents | Works. Set `ANTHROPIC_DEFAULT_FABLE_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL` and `ANTHROPIC_DEFAULT_SONNET_MODEL` too, or a subagent on one of these asks for a Claude model | Recorded, live |
| Workflows, agent teams | Works. Up to `OUTSHINE_CONVERSATIONS` agents run at a time, and the others wait | Live |
| `/compact`, `/btw`, titles of sessions | Works | Recorded |
| WebFetch | Works. Claude Code fetches the page, and the small model reads it | Live |
| Auto mode, commands in plan mode | Needs `CLAUDE_CODE_AUTO_MODE_SERVER=0`. Claude Code then has the model judge each risky call. Otherwise it waits for a verdict from the server, gets none and denies the call | Recorded, live |
| WebSearch | Needs a proxy. The search is a request of its own, whose only tool is `web_search_20250305`. The engine refuses it, and a proxy can answer it from a search engine | Recorded, live through a proxy |
| Count of thinking tokens while the model thinks | Missing. The API sends it as `estimated_tokens` in `thinking_delta` | |
| Fast mode, Remote Control, Artifacts | Claude Code turns them off for servers other than Anthropic's | |
| Cloud sessions, `/schedule`, voice | Run at Anthropic | |

`tools/outshine-code claude` sets the models of all tiers but `fable`.

## After an update of Claude Code

```sh
python3 tests/claude_code_requests.py
mise exec -- blood test --release -k 'Claude Code'
```

The first command takes ten seconds and needs Claude Code, `bwrap` and `socat`, but no GPU, model or network. It has Claude Code use the recorded features against a server that plays a script, and saves the requests with their texts cut short. The second fails if the engine refuses one of them or a field is new. Add a new field in `engine/claude_code_tests.blood` to `READ` or `WITHOUT_EFFECT`, once it is clear which it is.
