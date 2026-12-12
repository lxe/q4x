import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function q4x(pi: ExtensionAPI) {
  const applies = (model?: { provider: string, id: string }) =>
    model?.provider === "q4x" && model.id === "Qwen4-35B-A3B:swift";

  pi.on("before_agent_start", (event, ctx) => {
    if (!applies(ctx.model)) return;
    event.systemPromptOptions.promptGuidelines.push(
      "For an unclear request, inspect the local instructions and relevant state first. Make reversible progress where the evidence supports one interpretation. Ask before a consequential guess or external action beyond the request.",
      "Before shell work, identify what must stay unchanged. Use read-only inspection, check unfamiliar command arguments for output paths, and keep secrets out of tool output. For protected files compare checksums before and after changes.",
      "Use a focused tool call early. Test the smallest uncertain assumption with the actual tool. Put a short timeout on unproven tests that might hang. If one stalls, isolate the smallest failing input before retrying. When a check fails, read the error, change the cause, then rerun that check. Avoid repeating commands without new evidence.",
      "Verify the requested outcome directly, including a boundary case. For interactive work inspect the current screen after changes and verify the final state. Respect explicit limits on edits and test runs. Once verified, stop and report the result and any remaining uncertainty."
    );
    if (/\b(?:implement|function|algorithm|parser|script|program|coding|code|refactor|bug)\b|\.py\b/i.test(event.prompt)) {
      event.systemPromptOptions.promptGuidelines.push(
        "For code with multiple requirements, derive a tiny example for each independent rule before testing. Make secondary rules decisive in their own examples. If a check fails, calculate the expected answer by hand before changing either the code or the test. Keep those regression cases when you rerun."
      );
    }
    if (/https?:\/\/|\b(?:agent-browser|browser|website|webpage|ui[- ]only)\b/i.test(event.prompt)) {
      event.systemPromptOptions.promptGuidelines.push(
        "For browser work, start with agent-browser and inspect a visible snapshot. Refresh element references after navigation. When the user requests UI-only interaction, use visible controls throughout, including the first page load. Skip curl, direct HTTP, page source and script evaluation. Preserve existing browser sessions."
      );
    }
  });
  pi.on("before_provider_request", (event, ctx) => {
    if (!applies(ctx.model)) return;
    const p = event.payload as Record<string, unknown>;
    if (p.model !== ctx.model?.id || p.reasoning_effort !== "low") return;
    return { ...p, temperature: 0.75, top_p: 0.95, top_k: 20, presence_penalty: 0 };
  });
}
