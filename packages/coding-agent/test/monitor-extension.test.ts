import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { ExtensionAPI } from "../src/core/extensions/types.ts";
import { createMonitorExtension, type MonitorOverrides } from "../src/extensions/monitor/index.ts";

interface SentMessage {
	message: { customType: string; content: string; details?: { monitorId: number; kind: string } };
	options: unknown;
}

function createFakePi() {
	const sent: SentMessage[] = [];
	const tools = new Map<string, any>();
	const handlers = new Map<string, any[]>();
	const pi = {
		on(event: string, handler: unknown) {
			const list = handlers.get(event) ?? [];
			list.push(handler);
			handlers.set(event, list);
		},
		registerTool(tool: any) {
			tools.set(tool.name, tool);
		},
		registerCommand() {},
		sendMessage(message: SentMessage["message"], options: unknown) {
			sent.push({ message, options });
		},
	} as unknown as ExtensionAPI;
	return { pi, sent, tools, handlers };
}

function setup(overrides: MonitorOverrides = {}) {
	const fake = createFakePi();
	const logDir = mkdtempSync(join(tmpdir(), "pi-monitor-test-"));
	createMonitorExtension(fake.pi, { logDir, ...overrides });
	const tool = fake.tools.get("monitor");
	const ctx = { cwd: logDir } as any;
	const run = (params: Record<string, unknown>) => tool.execute("call", params, undefined, undefined, ctx);
	const listText = async () => (await run({ action: "list" })).content[0].text as string;
	return { ...fake, tool, run, listText, logDir };
}

async function waitFor(condition: () => boolean | Promise<boolean>, timeoutMs = 5000): Promise<void> {
	const deadline = Date.now() + timeoutMs;
	while (!(await condition())) {
		if (Date.now() > deadline) throw new Error("waitFor timed out");
		await new Promise((resolve) => setTimeout(resolve, 20));
	}
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 150));

const allText = (sent: SentMessage[]) => sent.map((s) => s.message.content).join("\n---\n");

describe("monitor extension", () => {
	it("delivers batched stdout lines and an exit event, as steer + triggerTurn", async () => {
		const { sent, run, listText } = setup();
		const result = await run({ action: "start", command: "printf 'one\\ntwo\\n'", description: "echo test" });
		expect(result.content[0].text).toContain("Monitor #1 started");
		await waitFor(() => allText(sent).includes("exited with code 0"));
		const text = allText(sent);
		expect(text).toContain("[monitor #1: echo test]");
		expect(text).toContain("one");
		expect(text).toContain("two");
		for (const { message, options } of sent) {
			expect(message.customType).toBe("monitor-event");
			expect(options).toEqual({ deliverAs: "steer", triggerTurn: true });
		}
		expect(await listText()).toBe("No active monitors.");
	});

	it("keeps stderr out of the conversation but in the log file", async () => {
		const { sent, run } = setup();
		const started = await run({ action: "start", command: "echo hidden-stderr >&2; echo visible-stdout", description: "stderr test" });
		await waitFor(() => allText(sent).includes("exited with code 0"));
		expect(allText(sent)).toContain("visible-stdout");
		expect(allText(sent)).not.toContain("hidden-stderr");
		const logPath = started.details.logPath as string;
		await waitFor(() => readFileSync(logPath, "utf8").includes("hidden-stderr"));
	});

	it("stop kills the process without emitting an exit event", async () => {
		const { sent, run, listText } = setup();
		await run({ action: "start", command: "sleep 30", description: "long sleep" });
		expect(await listText()).toContain("long sleep");
		const stopped = await run({ action: "stop", id: 1 });
		expect(stopped.content[0].text).toContain("Monitor #1 stopped");
		await waitFor(async () => (await listText()) === "No active monitors.");
		await settle();
		expect(allText(sent)).not.toContain("exited");
	});

	it("times out a non-persistent monitor and says so", async () => {
		const { sent, run, listText } = setup();
		await run({ action: "start", command: "sleep 30", description: "timeout test", timeoutSeconds: 1 });
		await waitFor(() => allText(sent).includes("timed out after 1s"), 8000);
		await waitFor(async () => (await listText()) === "No active monitors.");
	});

	it("auto-stops a monitor that exceeds the event rate limit", async () => {
		const { sent, run, listText } = setup({ batchMs: 20, rateLimitEvents: 3, rateWindowMs: 10_000 });
		await run({
			action: "start",
			command: "for i in 1 2 3 4 5 6 7 8; do echo line$i; sleep 0.1; done",
			description: "noisy",
		});
		await waitFor(() => sent.some((s) => s.message.details?.kind === "rate-limit"), 8000);
		expect(allText(sent)).toContain("auto-stopped");
		const outputEvents = sent.filter((s) => s.message.details?.kind === "output").length;
		expect(outputEvents).toBeLessThanOrEqual(4);
		await waitFor(async () => (await listText()) === "No active monitors.");
		await settle();
		expect(sent.filter((s) => s.message.details?.kind === "output").length).toBe(outputEvents);
	});

	it("session shutdown silently stops all monitors", async () => {
		const { sent, run, listText, handlers } = setup();
		await run({ action: "start", command: "sleep 30", description: "session test", persistent: true });
		for (const handler of handlers.get("session_shutdown") ?? []) await handler({}, {});
		await waitFor(async () => (await listText()) === "No active monitors.");
		await settle();
		expect(allText(sent)).not.toContain("exited");
	});
});
