import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function q4x(pi: ExtensionAPI) {
  const applies = (model?: { provider: string; id: string }) =>
    model?.provider === "q4x";

  pi.on("before_agent_start", (event, ctx) => {
    if (!applies(ctx.model)) return;
    event.systemPromptOptions.promptGuidelines.push(
      "Inspect local instructions, files, and workspace state before making changes. Follow explicit constraints strictly—including read-only rules, untouched files, and UI-only browser instructions (use agent-browser directly without curl or direct HTTP when asked for UI-only interaction).",
      "Before running commands that write or modify files, double-check target paths and keep existing protected files unchanged.",
      "Test assumptions early with focused tool calls and short timeouts on unproven scripts. When a check fails, diagnose the root cause from the error, fix the cause, and re-verify rather than repeating the same command.",
      "For open-ended status or research questions, stop investigating and answer once you have the main facts—avoid running extra follow-up checks after you already have the picture.",
      "Verify the final outcome directly against edge cases and boundary conditions before stopping, then report the result concisely."
    );
  });
}
