import { existsSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Agent, type AgentTool } from "@earendil-works/pi-agent-core";
import {
	type AssistantMessage,
	type AssistantMessageEvent,
	type Context,
	EventStream,
	getModel,
} from "@earendil-works/pi-ai/compat";
import { Type } from "typebox";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AgentSession } from "../src/core/agent-session.ts";
import { convertToLlm } from "../src/core/messages.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";
import { createModelRegistry, getModelRuntime } from "./model-runtime-test-utils.ts";
import { createTestResourceLoader } from "./utilities.ts";

class MockAssistantStream extends EventStream<AssistantMessageEvent, AssistantMessage> {
	constructor() {
		super(
			(event) => event.type === "done" || event.type === "error",
			(event) => {
				if (event.type === "done") return event.message;
				if (event.type === "error") return event.error;
				throw new Error("Unexpected event type");
			},
		);
	}
}

function createAssistantMessage(text: string, overrides?: Partial<AssistantMessage>): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "anthropic-messages",
		provider: "anthropic",
		model: "mock",
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
		...overrides,
	};
}

describe("AgentSession mid-run compaction", () => {
	let session: AgentSession;
	let tempDir: string;

	beforeEach(() => {
		tempDir = join(tmpdir(), `pi-midrun-compaction-${Date.now()}`);
		mkdirSync(tempDir, { recursive: true });
	});

	afterEach(() => {
		session?.dispose();
		if (tempDir && existsSync(tempDir)) {
			rmSync(tempDir, { recursive: true });
		}
	});

	it("compacts at a turn boundary and continues the run on the compacted context", async () => {
		// Main-loop turn 1: tool call, modest usage, and a large tool result (so the cut point can
		// land past it). Turn 2: tool call with usage over the threshold. The boundary after turn 2
		// must compact mid-run so that the continuation of the SAME run (main-loop call 3) is built
		// from the summary instead of the original transcript.
		let callCount = 0;
		const mainLoopContexts: Context[] = [];

		const echoTool: AgentTool = {
			name: "echo",
			label: "Echo",
			description: "Echo text back",
			parameters: Type.Object({ text: Type.String() }),
			execute: async (_id, args) => ({
				content: [{ type: "text", text: (args as { text: string }).text === "big" ? "x".repeat(4000) : "echoed" }],
				details: undefined,
			}),
		};

		const model = getModel("anthropic", "claude-sonnet-4-5")!;
		const overThreshold = model.contextWindow - 16384 + 1000; // past the default reserve

		const agent = new Agent({
			getApiKey: () => "test-key",
			convertToLlm,
			initialState: { model, systemPrompt: "Test", tools: [] },
			streamFn: (_model, context) => {
				callCount++;
				// Summarization requests carry no tools; main-loop requests carry the echo tool.
				const isMainLoop = (context.tools?.length ?? 0) > 0;
				if (isMainLoop) mainLoopContexts.push(context);
				const call = isMainLoop ? mainLoopContexts.length : 0;
				const stream = new MockAssistantStream();
				queueMicrotask(() => {
					if (call === 1 || call === 2) {
						const usageTokens = call === 2 ? overThreshold : 5000;
						const msg: AssistantMessage = {
							...createAssistantMessage("Working on it."),
							stopReason: "toolUse",
							content: [
								{ type: "text", text: "Working on it." },
								{ type: "toolCall", id: `call_${call}`, name: "echo", arguments: { text: call === 1 ? "big" : "small" } },
							],
							usage: {
								input: usageTokens,
								output: 0,
								cacheRead: 0,
								cacheWrite: 0,
								totalTokens: usageTokens,
								cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
							},
						};
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "done", reason: "toolUse", message: msg });
					} else if (call === 0) {
						// A summarization request (mid-run compaction; split turns make two of these).
						const msg = createAssistantMessage("MIDRUN-SUMMARY-MARKER");
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "done", reason: "stop", message: msg });
					} else {
						const msg = createAssistantMessage("Final answer.");
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "done", reason: "stop", message: msg });
					}
				});
				return stream;
			},
		});

		const sessionManager = SessionManager.inMemory();
		const settingsManager = SettingsManager.create(tempDir, tempDir);
		const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
		await authStorage.modify("anthropic", async () => ({ type: "api_key", key: "test-key" }));
		const modelRegistry = await createModelRegistry(authStorage, tempDir);
		settingsManager.applyOverrides({ compaction: { enabled: true, keepRecentTokens: 100 } });

		session = new AgentSession({
			agent,
			sessionManager,
			settingsManager,
			cwd: tempDir,
			modelRuntime: getModelRuntime(modelRegistry),
			resourceLoader: createTestResourceLoader(),
			baseToolsOverride: { echo: echoTool },
		});

		const compactionEvents: string[] = [];
		session.subscribe((event) => {
			if (event.type === "compaction_start") compactionEvents.push(`start:${event.reason}`);
			if (event.type === "compaction_end") compactionEvents.push(`end:aborted=${event.aborted}`);
		});

		await session.prompt("ORIGINAL-PROMPT-MARKER");

		// Exactly three main-loop calls, with summarization calls squeezed between 2 and 3.
		expect(mainLoopContexts).toHaveLength(3);
		expect(callCount).toBeGreaterThan(3);
		expect(compactionEvents).toEqual(["start:threshold", "end:aborted=false"]);

		// A compaction entry was persisted mid-run.
		const compactionEntries = sessionManager.getEntries().filter((entry) => entry.type === "compaction");
		expect(compactionEntries).toHaveLength(1);

		// The continuation request was built from the compacted context: it carries the summary
		// and no longer starts from the original transcript.
		const continuationText = JSON.stringify(mainLoopContexts[2].messages);
		expect(continuationText).toContain("MIDRUN-SUMMARY-MARKER");
		expect(continuationText).not.toContain("ORIGINAL-PROMPT-MARKER");

		// The run finished cleanly and the session is reusable.
		expect(session.isStreaming).toBe(false);
	});

	it("does not compact at turn boundaries while under the threshold", async () => {
		let callCount = 0;

		const echoTool: AgentTool = {
			name: "echo",
			label: "Echo",
			description: "Echo text back",
			parameters: Type.Object({ text: Type.String() }),
			execute: async () => ({ content: [{ type: "text", text: "echoed" }], details: undefined }),
		};

		const model = getModel("anthropic", "claude-sonnet-4-5")!;
		const agent = new Agent({
			getApiKey: () => "test-key",
			initialState: { model, systemPrompt: "Test", tools: [] },
			streamFn: () => {
				callCount++;
				const call = callCount;
				const stream = new MockAssistantStream();
				queueMicrotask(() => {
					if (call === 1) {
						const msg: AssistantMessage = {
							...createAssistantMessage("Working on it."),
							stopReason: "toolUse",
							content: [
								{ type: "text", text: "Working on it." },
								{ type: "toolCall", id: "call_1", name: "echo", arguments: { text: "hello" } },
							],
							usage: {
								input: 5000,
								output: 0,
								cacheRead: 0,
								cacheWrite: 0,
								totalTokens: 5000,
								cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
							},
						};
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "done", reason: "toolUse", message: msg });
					} else {
						const msg = createAssistantMessage("Final answer.");
						stream.push({ type: "start", partial: msg });
						stream.push({ type: "done", reason: "stop", message: msg });
					}
				});
				return stream;
			},
		});

		const sessionManager = SessionManager.inMemory();
		const settingsManager = SettingsManager.create(tempDir, tempDir);
		const authStorage = AuthStorage.create(join(tempDir, "auth.json"));
		await authStorage.modify("anthropic", async () => ({ type: "api_key", key: "test-key" }));
		const modelRegistry = await createModelRegistry(authStorage, tempDir);
		settingsManager.applyOverrides({ compaction: { enabled: true, keepRecentTokens: 1 } });

		session = new AgentSession({
			agent,
			sessionManager,
			settingsManager,
			cwd: tempDir,
			modelRuntime: getModelRuntime(modelRegistry),
			resourceLoader: createTestResourceLoader(),
			baseToolsOverride: { echo: echoTool },
		});

		await session.prompt("hello");

		expect(callCount).toBe(2);
		expect(sessionManager.getEntries().filter((entry) => entry.type === "compaction")).toHaveLength(0);
	});
});
