![Grok Workbench](docs/banner.png)

# Grok Workbench

This is work built with Grok. You give it a goal. A team of Grok roles, defined in a YAML file you can swap, works in rounds on a shared workspace: one breaks the goal into tasks, one researches or drafts, one critiques gaps and errors, and one writes the deliverable. A role can call official xAI tools when the work needs them. The run stops when the critic's quality bar is met, or when it hits a round limit.

The same loop is not tied to one job. `examples/teams/studio-brief.yaml` produces an illustrated volunteer kit. `examples/teams/writing-desk.yaml` produces a plain-language handbook page and does not enable image tools. A different file is a different team.

这是用 Grok 做的一个可运行的多智能体工作台。你给出目标，一组可配置的 Grok 角色按轮协作：拆任务、调研或起草、挑错、写成最终交付。角色在需要时调用 xAI 官方工具。换一份团队配置，同一套循环就可以做另一类工作。质量由配置里指定的角色决定，默认是批评者说通过且没有阻塞项，否则跑到轮数上限。

## Reviewer path

No API key. From a fresh clone:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m grok_workbench show examples/runs/studio-brief/run.json
python -m grok_workbench dry-run --team examples/teams/writing-desk.yaml
python -m pytest
```

`python -m grok_workbench` is the command to use if the `grok-workbench` script is not on `PATH`. After the install, `grok-workbench` is the same entry point. GitHub Actions runs this test matrix on pull requests. The printed output of the offline commands is in [Offline demo](#offline-demo).

## Offline demo

No API key. After the install above:

```bash
python -m grok_workbench validate --team examples/teams/studio-brief.yaml
python -m grok_workbench dry-run --team examples/teams/writing-desk.yaml
python -m grok_workbench show examples/runs/studio-brief/run.json
```

`validate` checks a team file. `dry-run` prints the team, its tools, and the goal. `show` prints the checked-in studio-brief record (`source` is `illustrative-fixture`). These commands stay offline with `XAI_API_KEY` unset.

That terminal output is saved in `examples/offline/demo.txt`. A line that starts with `$` is the command. The lines under it are what the command printed. The kit is `examples/runs/studio-brief/deliverable.md`. Role files and the poster are under `examples/runs/studio-brief/workspace/`.

## Run the checked-in example

No API key is required to read a finished collaboration or to run the tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m grok_workbench show examples/runs/studio-brief/run.json
```

Open `examples/runs/studio-brief/deliverable.md` for the kit, and `examples/runs/studio-brief/workspace/` for each role's files. The poster is `workspace/images/r1-researcher-image-generation.png`.

That run is an illustrative fixture (`source` is `illustrative-fixture`). The prose and the poster show the record format, including web search, server-side code execution, image generation, and image understanding. They are not a capture from a live key. The poster is original artwork in the place a generated file would occupy. A live run sets `source` to `live` and replaces those bytes with API output.

In `run.json`, a tool's `content` is the model reply. The workspace note adds the heading, the query, and the citation list. That is the same split a live run writes.

`validate` and `dry-run` also stay offline:

```bash
python -m grok_workbench validate --team examples/teams/studio-brief.yaml
python -m grok_workbench dry-run --team examples/teams/writing-desk.yaml
```

## Live run

Create a key in the [xAI console](https://console.x.ai/) and keep it in the environment. The process reads `XAI_API_KEY`. It does not read a `.env` file unless you pass `--env-file`.

```bash
cp .env.example .env
# edit .env locally; it is gitignored

export XAI_API_KEY="your-key"
# or: python -m grok_workbench run --env-file .env --team ...

python -m grok_workbench run \
  --team examples/teams/studio-brief.yaml \
  --out runs/studio
```

Omit `--goal` to use the team's `example_goal`. Pass `--goal` to point the same team at something else. `runs/` is gitignored. The command writes `run.json`, `workspace/`, and `deliverable.md`. If that directory already has a run, `--resume` continues it and `--force` starts over.

Exit codes: `0` the run finished, `1` the API failed or the run was interrupted after a partial `run.json` was written, `2` the command was rejected before any call (missing or blank key, bad team file, bad env file, or refusing to overwrite). A tool that returns an error does not abort the run. The role sees that error and can revise. A failed tool is not the same as a failed model call.

A partial run keeps every finished turn. Continue it with the same output directory:

```bash
python -m grok_workbench run --resume --team examples/teams/studio-brief.yaml --out runs/studio
```

That reruns the role that failed and the roles after it. Notes from tools that already succeeded stay in the workspace. If that role asks for the same tool call again, the workbench reuses the saved artifact and does not call the API. A call with a different argument still runs. `--force` starts over instead. `--resume` and `--force` cannot be combined. A run that already stopped for the quality bar or the round limit is left as it is.

A live team spends API credits. Web search, X search, code execution, and image generation are billed by xAI. See the [xAI docs](https://docs.x.ai). If a call times out, raise `request_timeout_seconds` in the team file. The default is 240 seconds per request. Set `reasoning_effort: null` to omit that parameter and use the server default.

Model names are config, not constants. The defaults follow the current docs: chat `grok-4.7`, images `grok-imagine-image-2.0`.

## How a run works

Roles run in the order listed in the team file. Each role sees the workspace, then returns one JSON object (`summary`, `title`, `body`, `tool_calls`, `quality`). While that call is open, the CLI uses the SDK's `chat.stream()` and, on a terminal, prints tokens as they arrive, a `thinking…` line when reasoning starts, and the server-side tool name when one is invoked. A pipe or log file gets a single `writing…` line instead of the raw tokens. Image generation has no token stream; the line `generating image` is printed before that request returns. The saved `run.json` is still the finished turn, not the partial text. The workbench then runs the role's tool calls in order, writes the results into the workspace, and asks that role to revise. Later calls in the same batch can use an artifact created earlier in the batch (`artifact_id: latest` means the newest image).

After the round, the quality role's verdict is checked. With the default bar, the run stops only when `quality.met` is true and `blocking_gaps` is empty. The synthesizer still runs in that round, so the deliverable can reflect the acceptance. Otherwise the loop continues until `max_rounds`. `stop_reason` is `quality_bar`, `max_rounds`, `model_error`, or `interrupted`. The closing summary prints that reason, how many rounds ran, and whether `--resume` can continue the directory.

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
examples/offline/      saved output of the offline demo
tests/                 offline tests
```

`python -m grok_workbench` is the same entry point as `grok-workbench`.

## License

MIT. See [LICENSE](LICENSE).

## 中文说明

**给审阅者的最短路径（不需要密钥）**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m grok_workbench show examples/runs/studio-brief/run.json
python -m grok_workbench dry-run --team examples/teams/writing-desk.yaml
python -m pytest
```

如果终端找不到 `grok-workbench`，用 `python -m grok_workbench`。安装成功后两者相同。拉取请求上的 GitHub Actions 会在 Python 3.10、3.11、3.12 上跑这些测试。离线命令的打印结果见下方「离线演示」。

**离线演示**

不需要密钥。按上面的步骤安装后运行：

```bash
python -m grok_workbench validate --team examples/teams/studio-brief.yaml
python -m grok_workbench dry-run --team examples/teams/writing-desk.yaml
python -m grok_workbench show examples/runs/studio-brief/run.json
```

`validate` 检查团队文件。`dry-run` 打印团队、工具和目标。`show` 打印仓库里的 studio-brief 记录（`source` 是 `illustrative-fixture`）。这三条命令在没有 `XAI_API_KEY` 时也能跑，并且不会请求 API。

终端输出保存在 `examples/offline/demo.txt`。以 `$` 开头的行是命令，下面几行是该命令打印的内容。成稿在 `examples/runs/studio-brief/deliverable.md`。各角色的文件和海报在 `examples/runs/studio-brief/workspace/`。

**示例记录**

最终文稿在 `examples/runs/studio-brief/deliverable.md`。这是放进仓库的示例，用来看角色如何接力、工具调用在记录里长什么样。`run.json` 里工具的 `content` 是模型回复；工作区里的笔记会再加上标题、问题和引用列表。现场运行也是这个结构，并把 `source` 写成 `live`。海报是原创图，放在生成图片会占用的位置，不是 Images API 的返回。

`studio-brief` 做一份带图的志愿者说明。`writing-desk` 用同一套循环写一页手册，不启用图像工具。角色和工具都由 YAML 决定，不绑在发帖或投资上。

停止条件：配置里的质量角色（示例里是 critic）给出 `met: true` 且没有阻塞项，则本轮结束后停止；否则直到 `max_rounds`。若模型调用失败或运行被中断，已完成的回合会写入 `run.json`，进程退出码是 1。用同一目录继续，而不是从头再来：

```bash
python -m grok_workbench run --resume --team examples/teams/studio-brief.yaml --out runs/studio
```

已经成功的角色会保留。失败那一轮里已经完成的工具笔记也会留下，失败角色会重跑。如果它再次请求同一次工具调用，工作台会直接用工作区里的结果，不再请求 API。参数变了才会重新调用。`--force` 才是丢掉记录重新开始。已经因为质量通过或轮数用尽而结束的运行，不会被 `--resume` 重做。

没配密钥、密钥是空白、团队文件或 env 文件不合法，退出码是 2，并且不会去请求 API。单个工具失败不会中断整轮，角色会在修订时看到错误。

**现场运行**

密钥只放在本机环境变量 `XAI_API_KEY`，或通过 `--env-file` 读取本地文件。不要把 `.env` 或真密钥提交进仓库。

```bash
export XAI_API_KEY="你的密钥"
python -m grok_workbench run --team examples/teams/studio-brief.yaml --out runs/studio
```

会调用 xAI 官方接口并产生费用。搜索、代码执行和图像生成都需要这把密钥。代码执行在 xAI 的沙箱里，不会在你的电脑上跑模型写的代码。

现场运行时，每个角色的回复会边生成边打印，不会一直停到整段返回。推理阶段显示 `thinking…`，服务端工具会显示工具名，图像生成会在请求返回前显示 `generating image`。写入 `run.json` 的仍是完成后的回合，不是半截文本。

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
