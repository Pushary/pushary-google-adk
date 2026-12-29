# pushary-google-adk

Phone approvals for [Google ADK](https://adk.dev) agents. Your agent asks, a person taps Approve or Deny.

[Published on PyPI](https://pypi.org/project/pushary-google-adk/) · [Integration guide](https://pushary.com/docs/agents/adapters?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=readme)

## What happens

1. The agent calls a tool you named, such as `issue_refund`. Before the tool runs, the person gets a push notification on their phone with the tool name and a short view of its arguments.
2. They tap Approve or Deny. Approve runs the tool in the same run. Deny, no answer in time, or any error returns a denial the model can read, and the tool does not run.
3. If they miss the push, Pushary can phone them, read the request out and take the answer by voice. The agent continues with that answer, the same as a tap.

Pushary hosts the phone delivery, the phone call, the decision record and the [audit log](https://pushary.com/docs/agents/audit-log?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=readme). Your app keeps the ADK run, its sign-in and the tools themselves.

## Install

```sh
pip install pushary-google-adk
export PUSHARY_API_KEY=pk_xxx.xxx
```

Requires Python 3.10+, `google-adk` 1.27 or later below 3 but not 2.0 to 2.10, because those versions run tools in a graph without asking plugins, and the public Pushary SDK 2.17.0 or later below 3. The person who approves installs the free Pushary app ([iPhone](https://apps.apple.com/us/app/pushary/id6785677563), [Android](https://play.google.com/store/apps/details?id=com.pushary.app)).

## Ask your customers before a tool runs

For a product whose agent acts for its own customers. Needs the [Pushary Partner plan](https://pushary.com/partners?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=readme), from $99 a month. [Connect your first customer](https://pushary.com/sign-up?from=agent&plan=partner&utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=partner-start).

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from pushary_google_adk import PusharyApprovals, connect

link = connect(customer.id)  # once per customer: show them this link

def issue_refund(order_id: str) -> dict:
    """Refund an order."""
    return refund_order_once(order_id)

agent = LlmAgent(name="support", model="gemini-flash-latest", tools=[issue_refund])

app = App(
    name="support",
    root_agent=agent,
    plugins=[PusharyApprovals(tools=["issue_refund"], external_id=lambda context: context.user_id)],
)
runner = InMemoryRunner(app=app)
```

`PusharyApprovals` is an [ADK plugin](https://adk.dev/plugins/). It runs before every tool call in the app, also in sub-agents and in agents used as tools. A tool not in `tools` runs untouched. ADK does not send code execution or tools that run on Google's side, such as built-in search, through plugins, so those cannot be protected. For a listed tool it asks the person and waits. The tool runs only on an explicit yes. A no, an expired question, a stopped agent, a network error or an answer it cannot read all deny the call, and the model reads why. A missing key fails when you create the plugin.

`connect(external_id)` returns a single-use link. The customer opens it once; it shows your product's name and logo and connects their phone. They never sign up or pay.

### Who is asked comes from your code

`external_id` is fixed when you create the plugin, or read from the ADK context. `context.user_id` is the user id your server passes to the runner. It is never read from the model's tool arguments, so a prompt-injected agent cannot send the approval to someone else. Do not read it from session state that a tool can change.

### Keep it last

ADK runs plugins in order, and an agent's own `before_tool_callback` after all plugins. Both can change a tool's arguments. Put `PusharyApprovals` last in `plugins`, and do not change the arguments of a protected tool in an agent's `before_tool_callback`, or the tool runs with something the person did not see. An earlier plugin that answers a call itself also skips the question, and the tool does not run.

An `AgentTool` with `include_plugins=False` runs without your plugins, so its tools are not protected.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `tools` | required | Names of the tools that need a yes, as the model sees them. |
| `external_id` | required | The person to ask, or a function of the ADK tool context. |
| `timeout_seconds` | `60` | How long the person has, at least 60. The question closes when the wait ends, unless a rule on your site sets its own answer time. |
| `question` | tool name plus arguments | A function `(tool_name, tool_args) -> str` for the text on the phone. The default text is cut when the arguments are long, so for money or deletion write your own and put the amount or the target first. |
| `policy` | `True` | Rules on your site answer first and can allow or deny without paging anyone. `False` always asks a person. |
| `fallback` | none | Also asks a backup person if the customer has not answered, for example `{"team": {"targetKind": "role", "targetRole": "admin"}, "afterSeconds": 300}`. Set `timeout_seconds` higher than `afterSeconds`. |
| `name` | `pushary_approvals` | The plugin's name. Give each one its own name if you use more than one. |
| `agent_name`, `require_reachable`, `api_key`, `base_url` | | Passed to the Pushary SDK. |

Each wait runs on its own thread, so other runs keep going. If you cancel a run, the tool does not run, and the question stays on the phone until its time is up.

Every call gets its own question, even when the model repeats a tool call id or agents run in parallel. After ADK's own confirmation or an interrupted run, the same call keeps its answer if the session kept its events and the call id is unique. Otherwise the person is asked again, also after an ADK sign-in and for a tool in a graph.

Make protected tools safe to repeat. If the same call is resumed twice at once, or is stopped while the tool is running and then resumed, ADK can run it twice on one answer.

### In a graph

A denied tool returns `{"error": "..."}`, and ADK passes that to the next node like any other result. Check for `error` before a step that depends on the yes.

### With ADK's own tool confirmation

A tool with `require_confirmation=True` still asks for ADK's confirmation after the yes on the phone. Use one of the two.

The run waits in your process, so set `timeout_seconds` to a time your server keeps the run open.

## Let the model ask a question

`pushary_tool` gives the model an `ask_human` tool for a yes or no, a choice, or a written answer.

```python
from pushary_google_adk import pushary_tool

agent = LlmAgent(
    name="support",
    model="gemini-flash-latest",
    tools=[issue_refund, pushary_tool(lambda context: context.user_id)],
)
```

The model decides whether to call it, so keep `PusharyApprovals` on any tool that must not run without a yes. `pushary_tool` also accepts `agent_name`, `timeout_seconds`, `fallback`, `api_key` and `base_url`.

## Phone calls

A call is opt-in for each person: they turn calls on and confirm their phone number. Calls ring numbers in Germany, Austria, Switzerland, the United Kingdom, the Netherlands, France, the United States and Canada. They are off in strict data mode and are not part of the student plan. On a Partner plan, calls to your users start after the trial.

Included call minutes:

| Plan | Minutes |
| --- | --- |
| Agent | 10 a month |
| Agent Pro | 20 a month |
| Team | 60 a month |
| Partner Launch | 30 for calls to your customers |
| Partner Growth | 300 for calls to your customers |
| Partner Scale | 1,000 for calls to your customers |

Calls are for questions to your customers. Do not count on a call for a question from your own ADK agent, which waits on your phone. With calls on, you can also [call Pushary](https://pushary.com/docs/agents/phone-calls?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=readme#when-you-call-pushary) yourself and hear what is waiting.

For your customers, you also turn calls on in the dashboard under Calls, with a verified brand name, and use a full-access key: a key bound to one customer never places a call. A call rings after the delay set there, 120 seconds by default. Outside the customer's calling hours (8 to 21 by default) it waits for the next window if the decision is still open then, and past their daily call limit it does not ring. With about 20 seconds of ringing and up to 3 minutes of talk, raise `timeout_seconds` to 360 or more when you want a call to be possible:

```python
PusharyApprovals(tools=["issue_refund"], external_id=customer.id, timeout_seconds=600)
```

Only yes or no questions of 300 characters or fewer are read out. Keep the arguments of protected tools short, or pass `question=`.

`PusharyApprovals` returns approve or deny, not the call plan. To see whether a call is planned, create the decision with the Pushary SDK:

```python
from pushary import PusharyServer

decision = PusharyServer(api_key=api_key).decisions.create(
    "Refund 240 EUR to order 1182?",
    external_id=customer.id,
    escalate={"call": {"afterSeconds": 120}},
    idempotency_key="refund-1182",
)
decision.get("phoneCall")            # {"status": "planned", "ringsAt": "..."}
decision.get("phoneCallNotPlanned")  # or {"reason": "no_confirmed_number"}, for example
```

## Run without a model or phone

```sh
pip install -e '.[test]'
python examples/refund.py
python -m pytest tests
python -m mypy
```

The example and tests run a real ADK agent with a scripted model and a simulated Pushary. They do not test live push delivery or a real call.

To run against the Pushary API without a phone, set `PUSHARY_API_KEY` to a [sandbox key](https://pushary.com/docs/agents/embed-testing?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=guide#api-sandbox). Any plan or trial can make one. A simulator answers right away, with yes or the first option, and nobody gets a notification. Leave out the `connect` call: a sandbox key can't connect a customer.

## Links

- [Adapters guide](https://pushary.com/docs/agents/adapters?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=readme).
- [Pricing](https://pushary.com/pricing?utm_source=github&utm_medium=oss-adapter&utm_campaign=pushary-google-adk&utm_content=readme).
- Other adapters: [Strands Agents](https://github.com/Pushary/pushary-strands), [Pydantic AI](https://github.com/Pushary/pushary-pydantic-ai), [OpenAI Agents SDK](https://github.com/Pushary/pushary-openai-agents), [LangGraph](https://github.com/Pushary/pushary-langgraph).
