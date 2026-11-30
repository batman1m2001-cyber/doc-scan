# 10. A Claude Code session as a model

An `llm:` resource is usually an API with a key. `api_type: claude-code` is a
**Claude Code session** instead: signed in the way the VS Code extension is,
billed to that person's Claude subscription, no key. A graph does not know the
difference.

Use it for work a person starts and waits for (a draft from a document, a
proposed change, an assistant's answer). For a service many people call who
have no Claude subscription of their own, or for an agent that calls tools,
use an API type.

## The resource

```yaml file=resources.yaml
llm:drafter:
  api_type: claude-code
  model: haiku            # haiku, sonnet, opus, or a full Claude model id
```

| Setting | Default | Meaning |
|---|---|---|
| `model` | `sonnet` | which Claude model the session answers with |
| `machine_login` | `true` | fall back to this machine's own Claude Code login. Set `false` on a server other people use |
| `accounts` | `any` | `own`: every caller must be signed in themselves, no shared sign-in, no machine login |
| `parallel` | `2` | calls at once per sign-in; the rest wait |
| `timeout` | `900` | seconds one answer may take |
| `home` | `~/.operonx/claude` | where sign-ins live (`OPERONX_CLAUDE_HOME` also sets it) |

The machine needs Claude Code installed: `claude` on `PATH`, the VS Code
extension, or `OPERONX_CLAUDE_BIN` naming the binary.

## Who a call runs as

```python
import asyncio

from operonx.core.registry import ResourceHub

llm = ResourceHub.from_yaml("resources.yaml").get("llm:drafter")
print(asyncio.run(llm.account_status("lan")))
# {'signed_in': True, 'email': '...', 'source': 'machine'}   source: own / shared / machine / None
```

A call uses the first of these that is signed in:

1. **the caller's own** sign-in, `~/.operonx/claude/<account>/`
2. **the shared** sign-in, `~/.operonx/claude/_shared/`
3. **this machine's** Claude Code login, when `machine_login` is true

Nobody signed in: the call fails at once with `ClaudeCodeSignedOut`. No
process is started and nothing is retried.

## Calling it

An ordinary `LLMOp`. The caller's account is not an argument of the op: wrap
the run in `use_account`, with the id your product gives the person.

```python norun
from operonx import END, START, Operon, graph
from operonx.providers.llms import claude_code
from operonx.providers.ops import LLMOp


@graph
def draft(document):
    answer = LLMOp.of(
        resource="drafter",
        prompt={"system": "Write a short summary.", "user": "{document}"},
        document=document,
    )
    START >> answer >> END


async def draft_for(user_id: str, document: str) -> str:
    with claude_code.use_account(user_id):       # this person's own sign-in, if they have one
        out = await Operon(draft, params={"document": None}).run({"document": document})
    return out["content"]
```

Two people's calls run side by side as two processes on two accounts; they
share no limit and no history. `use_account` follows the tasks started inside
it. It does not cross into another process: a Job run by a separate worker
runs on the shared sign-in.

## Signing in from a web page

A server has no browser, so signing in is a link and a code:

```python norun
login = await claude_code.start_login("lan")     # no account: the shared sign-in
show(login.url)                                   # the person opens it in their own browser
result = await login.finish(code_they_pasted)     # {"signed_in": True, "email": "...", "error": None}

await claude_code.status("lan")                   # what a call by "lan" would use
await claude_code.own_status("lan")               # that one sign-in only
await claude_code.logout("lan")
```

Keep the `Login` object between the two requests (a dict by `login.id`). One
nobody finishes ends itself after ten minutes; `await login.cancel()` ends it
sooner. The code is never kept and never appears in `error`. These calls only
write under `~/.operonx/claude/`: the machine's own login is never signed in
or out.

From a terminal:

```bash
operonx claude status [--account lan]
operonx claude login  [--account lan]
operonx claude logout [--account lan]
```

## What differs from an API

- **No tools.** A call with `tools=` is refused; an agent needs an API type.
- **One answer per call.** `n > 1` is refused.
- `temperature`, `top_p` and the penalties are ignored: Claude Code has no
  such settings.
- A JSON schema in `response_format` is honoured.
- **Cost.** A subscription bills nothing per call, so the op's `cost_usd` is
  `None`. What the call would have cost on the API is on the model's reply as
  `usage.notional_cost_usd`.
- Each call starts a process: allow two to five seconds before the first word.
- The session runs with no tools, no MCP servers, no settings files and an
  empty working directory. It reads nothing on the machine.
