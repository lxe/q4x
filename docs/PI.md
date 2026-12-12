# Pi configuration for Q4x with Swift

This profile starts Pi on `Qwen4-35B-A3B:swift` at low reasoning effort. Q4x uses the base checkpoint with the Swift attention overlay and eight routed experts per token. The profile changes which weights the server selects, how Pi prompts the model, and how much context Pi retains. It requires no training.

## Setup

Load the [Swift attention overlay](https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x-overlay) by adding `--attn-overlay swift=/path/to/swift-attn-overlay.q4x` to the [Q4x launch command](../README.md#quick-start). Leave `--moe-top-k` at its default of eight. Check that `/health` lists the Swift model, reports `moe_top_k` as 8 and has a `ctx` of 524288.

Q4x keeps the model in GPU memory while the server runs. Starting a new Pi session reuses those weights. A server dedicated to Swift can load the standalone Swift checkpoint directly, with Pi configured to request the model ID that server advertises.

For [Swift-calibrated experts](../README.md#expert-calibration-for-swift), add `--expert-weights-from /path/to/swift-qwen4-best-v2.q4x` to the server alongside the attention overlay. Pi uses the same model IDs. Every model on that server shares those experts. For a stock base comparison, omit the expert override and select the unsuffixed model.

The example files target Pi 1.10.0 and a Q4x server on localhost port 8090. Change `providers.q4x.baseUrl` in [models.json](../examples/pi/models.json) for a remote host. The example assumes a server without authentication.

To try the profile separately from an existing Pi configuration, run these commands from the Q4x repository root.

```sh
profile=$(mktemp -d)
mkdir -p "$profile/extensions"
cp examples/pi/models.json examples/pi/settings.json "$profile/"
cp examples/pi/q4x-swift.ts "$profile/extensions/"
PI_CODING_AGENT_DIR="$profile" pi
```

To make it the default, merge the `q4x` provider into `~/.pi/agent/models.json` and the [settings](../examples/pi/settings.json) into `~/.pi/agent/settings.json`. Preserve any existing credentials, other providers, models and compaction overrides. Put [q4x-swift.ts](../examples/pi/q4x-swift.ts) in `~/.pi/agent/extensions/`. Start a new session with `pi`. A resumed session can have its own model selection.

For a one-session comparison, run `pi --provider q4x --model Qwen4-35B-A3B --thinking low`. To revert the default, set `defaultModel` to `Qwen4-35B-A3B`. The extension only acts on the Swift model under the `q4x` provider.

## Request and context settings

| Setting | Original Pi setup | Tuned Swift profile |
|---|---:|---:|
| Reasoning effort | low | low |
| Temperature | 1.0 | 0.75 |
| Top-p / vocabulary top-k | 0.95 / 20 | 0.95 / 20 |
| Presence penalty | 0 | 0 |
| Output ceiling per response | 32,768 | 16,384 |
| Context advertised to Pi | 1,048,576 | 524,288 |
| Compaction reserve | 20,480 | 393,216 |
| Compact above | 1,028,096 | 131,072 |
| Approximate recent tokens retained | 32,768 | 32,768 |

The extension sets sampling values in `before_provider_request` only for low-effort Swift requests. Other effort levels inherit server sampling. Vocabulary top-k limits the next-token candidates. The independent server flag `--moe-top-k` selects how many experts evaluate each token.

The original Pi window exceeded the actual server limit. Both model entries now match the server. Pi starts compaction when estimated context exceeds the window minus the reserve. With Swift, that leaves a long buffer for tool output and further work. The selectable base model now has a 65,536-token reserve and compacts above 458,752.

The chosen Swift threshold is a starting point for long sessions. We checked the installed Pi threshold logic at the boundary. In a separate four-turn test with the trigger lowered to 6,000 and retention to 1,600, Pi compacted at 8,537 tokens and recovered a release name and ticket number from the summary. The short benchmark tasks did not exercise the production threshold.

## Instructions added to Pi

The `before_agent_start` hook appends guidelines to Pi's existing system prompt. The [extension source](../examples/pi/q4x-swift.ts) contains the exact text and trigger patterns.

- For ambiguous tasks, inspect relevant state, make reversible progress and clarify consequential guesses.
- Before shell work, identify protected inputs and check which arguments name outputs. Verify protected files by checksum. In an earlier trial, passing two filenames to `xxd` overwrote a fixture during inspection.
- Test a small assumption early. Bound tests that could hang, isolate failures, fix the cause and stop once the requested outcome is verified.
- When the prompt contains coding terms or a `.py` filename, test each requirement independently. A scheduling test needed two equally profitable schedules of equal size so the ID tie-break could determine the answer.
- When the prompt mentions browser work or a URL, start with agent-browser and refresh element references after navigation. A UI-only request excludes fetching the first page with curl. Browser access requires the agent-browser CLI.

These instructions guide the model. They do not enforce file permissions, tool restrictions or timeouts.

## Measurements

The server used two RTX 3090s capped at 230 W each, the v2 quant, expert split 0.42, INT8 KV, MTP and burst editing. The two-turn terminal buckyball task averaged 153.8 seconds on base and 61.8 seconds with Swift. Calibrated 16-expert routing averaged 85.4 seconds on base and 82.9 seconds with Swift. Each 16-expert variant produced an unusable animation on one of two seeds. We kept eight experts for the Pi trials.

The [per-task results](../eval/pi-swift.csv) cover full Pi sessions with seeds 42 and 73. Each task had five minutes and an isolated workspace. Wall time includes tool calls and verification and excludes Pi startup. The browser test used a local practice site with a disposable profile. MCP and skill discovery were disabled for the scored runs. A separate read-only check loaded the agent-browser skill and confirmed the two eligible offers without booking either.

| Profile | Strict passes | Total seconds | Generated tokens | Tool errors |
|---|---:|---:|---:|---:|
| Base | 7/10 | 264.9 | 51,191 | 9 |
| Swift with initial guidance and lower temperature | 8/10 | 170.3 | 33,289 | 8 |
| Revised shell, browser and timeout guidance | 9/10 | 170.5 | 33,518 | 9 |
| Final profile with independent coding checks | 10/10 | 187.2 | 37,752 | 3 |

The judge checked the browser request log and receipt after a sold-out offer, symlinks and protected files after a rollout, and exact cent totals after reconciling overlapping exports. It compared the scheduler against 260 exhaustive cases and a 2,000-job chain. Parser checks covered 500 randomized inputs, incremental delivery and preservation of the original tests.

The final profile took 29% less time and generated 26% fewer tokens than base. It took 16.7 seconds longer than the previous revision and recovered the missed tie-break. Reported thinking text fell from 123,637 to 74,763 characters. That length measures reasoning volume and cannot establish how often the agent got stuck.

These tasks were used for tuning. We reran both coding tasks at both seeds after the last instruction change and retained the six results with unchanged prompts. The scores do not estimate accuracy on unseen tasks. Identical seeds can yield different completions. A separate guided trial at temperature 1.0 required intervention to stop a runaway generated test. We counted it as assisted and subsequently limited Python test resources. The comparisons cannot isolate the effect of temperature alone.
