# Grok Workbench

This is work built with Grok. You give it a goal. A team of Grok roles, defined in a YAML file you can swap, works in rounds on a shared workspace: one breaks the goal into tasks, one researches or drafts, one critiques gaps and errors, and one writes the deliverable. A role can call official xAI tools when the work needs them. The run stops when the critic's quality bar is met, or when it hits a round limit.

The same loop is not tied to one job. `examples/teams/studio-brief.yaml` produces an illustrated volunteer kit. `examples/teams/writing-desk.yaml` produces a plain-language handbook page and does not enable image tools. A different file is a different team.

这是用 Grok 做的一个可运行的多智能体工作台。你给出目标，一组可配置的 Grok 角色按轮协作：拆任务、调研或起草、挑错、写成最终交付。角色在需要时调用 xAI 官方工具。换一份团队配置，同一套循环就可以做另一类工作。

## Run the checked-in example

No API key is required to read a finished collaboration or to run the tests.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

grok-workbench show examples/runs/studio-brief/run.json
```

Open `examples/runs/studio-brief/deliverable.md` for the kit, and `examples/runs/studio-brief/workspace/` for each role's files. The poster is `workspace/images/r1-researcher-image-generation.png`.

That run is an illustrative fixture (`source` is `illustrative-fixture`). The prose and the poster show the record format, including web search, server-side code execution, image generation, and image understanding. They are not a capture from a live key. The poster is original artwork in the place a generated file would occupy. A live run sets `source` to `live` and replaces those bytes with API output.

`validate` and `dry-run` also stay offline:

```bash
grok-workbench validate --team examples/teams/studio-brief.yaml
grok-workbench dry-run --team examples/teams/writing-desk.yaml
```

## Live run

Create a key in the [xAI console](https://console.x.ai/) and keep it in the environment. The process reads `XAI_API_KEY`. It does not read a `.env` file unless you pass `--env-file`.

```bash
cp .env.example .env
# edit .env locally; it is gitignored

export XAI_API_KEY="your-key"
# or: grok-workbench run --env-file .env --team ...

grok-workbench run \
  --team examples/teams/studio-brief.yaml \
  --out runs/studio
```

Omit `--goal` to use the team's `example_goal`. Pass `--goal` to point the same team at something else. `runs/` is gitignored. The command writes `run.json`, `workspace/`, and `deliverable.md`. Pass `--force` to overwrite an existing `run.json`.

A live team spends API credits. Web search, X search, code execution, and image generation are billed by xAI. See the [xAI docs](https://docs.x.ai). If a call times out, raise `request_timeout_seconds` in the team file. The default is 240 seconds per request. Set `reasoning_effort: null` to omit that parameter and use the server default.

Model names are config, not constants. The defaults follow the current docs: chat `grok-4.7`, images `grok-imagine-image-2.0`.

## How a run works

Roles run in the order listed in the team file. Each role sees the workspace, then returns one JSON object (`summary`, `title`, `body`, `tool_calls`, `quality`). The workbench runs the tool calls in order, writes the results into the workspace, and asks that role to revise. Later calls in the same batch can use an artifact created earlier in the batch (`artifact_id: latest` means the newest image).

After the round, the quality role's verdict is checked. With the default bar, the run stops only when `quality.met` is true and `blocking_gaps` is empty. The synthesizer still runs in that round, so the deliverable can reflect the acceptance. Otherwise the loop continues until `max_rounds`.

Code execution is the official server-side sandbox (`xai_sdk.tools.code_execution`). This program does not run model-written code on your machine. `store_messages` is left off, so role turns are not persisted on the xAI side by this client.

## Tools

Every tool below is a real SDK call. Tests replace the backend and do not touch the network. All of them need `XAI_API_KEY` for a live run.

| Workbench tool | Official API | What it does |
| --- | --- | --- |
| `web_search` | `xai_sdk.tools.web_search` | Live web search. Optional domain filters (five, and not both allow and exclude), image understanding of pages, image search, and a user location. |
| `x_search` | `xai_sdk.tools.x_search` | Search public posts on X. It does not post. Optional handles, dates, and image or video understanding. |
| `code_execution` | `xai_sdk.tools.code_execution` | Python in xAI's sandbox for arithmetic and checks. |
| `image_generation` | `Client.image.sample` | Images API. The role supplies the prompt; the file is saved in the workspace. `source_artifact_id` edits a workspace image. |
| `image_understanding` | `xai_sdk.chat.image` | Sends a workspace image (PNG or JPG, up to 10 MiB, as a data URL) or an `https` URL to Grok and asks a question. |

`server_side_tool_usage` on chat tools uses the SDK's enum names, such as `SERVER_SIDE_TOOL_WEB_SEARCH`. If a reply does not report that usage, the tool result keeps the text and adds a warning instead of pretending the tool ran.

Image generation goes through the Images API rather than the server-side `image_generation` tool, because the role already wrote the prompt and the workbench needs the bytes on disk. Aspect ratios, `1k`/`2k` resolution, and `low`/`medium` quality match the Python SDK.

## Team file

```yaml
name: studio-brief
model: grok-4.7
image_model: grok-imagine-image-2.0
max_rounds: 3
max_tool_batches: 1
quality_bar:
  role: critic
  require_met: true
  max_blocking_gaps: 0
roles:
  - id: planner
    kind: planner
    system: |
      Break the goal into tasks.
    tools: []
```

`kind` is `planner`, `researcher`, `critic`, `synthesizer`, or `custom`. It adds a short instruction; the `system` field is the job. `tools` is the allow-list. A role that asks for a tool it was not given gets an error in the transcript and the API is not called. The role named in `quality_bar.role` is the one whose verdict can stop the run. `final: true`, or `kind: synthesizer`, marks the deliverable.

Unknown keys and unknown tool names fail `validate`.

## Tests

```bash
python -m pytest
```

The suite covers config loading, the round loop, quality-bar and max-round stops, tool dispatch and argument checks, workspace handoff (including a later tool reading an image the same batch just wrote), SDK request construction, and the checked-in example. Nothing in the suite calls the API.

## Layout

```
src/grok_workbench/    orchestrator, team loader, workspace, SDK backend, tools
examples/teams/        studio-brief and writing-desk
examples/runs/         illustrative studio-brief transcript and workspace
tests/                 offline tests
```

`python -m grok_workbench` is the same entry point as `grok-workbench`.

## License

MIT. See [LICENSE](LICENSE).

## 中文说明

**安装**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**不需要密钥也能看懂**

```bash
grok-workbench show examples/runs/studio-brief/run.json
```

最终文稿在 `examples/runs/studio-brief/deliverable.md`。这是一份放进仓库的示例记录，用来展示角色如何接力、工具调用如何出现在记录里。海报是占位的原创图，不是 Images API 的返回。现场运行会写成 `source: live`。

校验配置（不联网）：

```bash
grok-workbench validate --team examples/teams/studio-brief.yaml
grok-workbench dry-run --team examples/teams/writing-desk.yaml
```

`writing-desk` 是同一套工作台的另一种任务：写一页手册，不启用图像工具。

**现场运行**

密钥只放在本机环境变量 `XAI_API_KEY`，或通过 `--env-file` 读取本地文件。不要把 `.env` 或真密钥提交进仓库。

```bash
export XAI_API_KEY="你的密钥"
grok-workbench run --team examples/teams/studio-brief.yaml --out runs/studio
```

会调用 xAI 官方接口并产生费用。搜索、代码执行和图像生成都需要这把密钥。代码执行在 xAI 的沙箱里，不会在你的电脑上跑模型写的代码。

**测试**

```bash
python -m pytest
```

测试会模拟模型和工具，不需要密钥。

**工具对照**

| 工作台工具 | 官方接口 |
| --- | --- |
| `web_search` | `xai_sdk.tools.web_search` |
| `x_search` | `xai_sdk.tools.x_search`（只搜索，不发帖） |
| `code_execution` | `xai_sdk.tools.code_execution` |
| `image_generation` | `Client.image.sample` |
| `image_understanding` | `xai_sdk.chat.image` |
