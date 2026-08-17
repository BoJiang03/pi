/**
 * Monitor extension (fork-only): background event-stream monitors.
 *
 * The `monitor` tool spawns a shell command whose stdout lines become events
 * injected into the conversation as `monitor-event` custom messages. Delivery
 * rides pi's existing seams: while the agent is running, events enter the
 * steering queue and land at the next turn boundary; while idle, they trigger a
 * fresh agent run (`sendMessage` with `deliverAs: "steer"` + `triggerTurn: true`
 * dispatches both cases). Lines arriving within one batch window are merged
 * into a single event. stderr never reaches the conversation — the full
 * stdout+stderr stream is appended to a log file the model can read.
 *
 * Guard rails: non-persistent monitors are killed after a timeout, and a
 * monitor whose events exceed the rate window is auto-stopped so a noisy
 * command cannot flood the context.
 */

import type { ChildProcess } from "node:child_process";
import { spawn } from "node:child_process";
import type { WriteStream } from "node:fs";
import { createWriteStream, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import type { ExtensionAPI } from "../../core/extensions/types.ts";
import {
	getShellConfig,
	getShellEnv,
	killProcessTree,
	trackDetachedChildPid,
	untrackDetachedChildPid,
} from "../../utils/shell.ts";
import { capEventLines, formatEventText, formatMonitorRow, pruneWindow, splitLines } from "./pure.ts";

const BATCH_MS = 200;
const RATE_LIMIT_EVENTS = 20;
const RATE_WINDOW_MS = 60_000;
const DEFAULT_TIMEOUT_SECONDS = 300;
const MAX_TIMEOUT_SECONDS = 3600;
const MAX_EVENT_LINES = 50;
const MAX_LINE_CHARS = 2000;

export interface MonitorOverrides {
	batchMs?: number;
	rateLimitEvents?: number;
	rateWindowMs?: number;
	logDir?: string;
}

type StopReason = "manual" | "timeout" | "rate-limit" | "session" | "error";

interface MonitorProc {
	id: number;
	description: string;
	command: string;
	child: ChildProcess;
	pid: number | undefined;
	logPath: string;
	log: WriteStream;
	lineCarry: string;
	pending: string[];
	flushTimer: NodeJS.Timeout | undefined;
	timeoutTimer: NodeJS.Timeout | undefined;
	eventTimes: number[];
	eventCount: number;
	startedAt: number;
	persistent: boolean;
	timeoutSeconds: number;
	stopReason: StopReason | undefined;
}

export function createMonitorExtension(pi: ExtensionAPI, overrides: MonitorOverrides = {}): void {
	const batchMs = overrides.batchMs ?? BATCH_MS;
	const rateLimitEvents = overrides.rateLimitEvents ?? RATE_LIMIT_EVENTS;
	const rateWindowMs = overrides.rateWindowMs ?? RATE_WINDOW_MS;
	const logDir = overrides.logDir ?? join(tmpdir(), "pi-monitor");

	const monitors = new Map<number, MonitorProc>();
	let nextId = 1;

	function deliver(mon: MonitorProc, lines: string[], note?: string, kind = "output"): void {
		// Runs from timer/stream callbacks: a throw here (e.g. stale runtime after a
		// session switch the cleanup hooks missed) would be an uncaught exception.
		try {
			pi.sendMessage(
				{
					customType: "monitor-event",
					content: formatEventText(mon.id, mon.description, lines, note),
					display: true,
					details: { monitorId: mon.id, kind },
				},
				{ deliverAs: "steer", triggerTurn: true },
			);
		} catch {
			terminate(mon, "error");
		}
	}

	function flush(mon: MonitorProc): void {
		mon.flushTimer = undefined;
		if (mon.stopReason !== undefined || mon.pending.length === 0) return;
		const capped = capEventLines(mon.pending, MAX_EVENT_LINES, MAX_LINE_CHARS);
		mon.pending = [];
		const note = capped.dropped > 0 ? `[${capped.dropped} more lines omitted — see log file]` : undefined;
		deliver(mon, capped.lines, note);
		mon.eventCount++;
		mon.eventTimes = pruneWindow(mon.eventTimes, Date.now(), rateWindowMs);
		if (mon.eventTimes.length > rateLimitEvents) {
			terminate(mon, "rate-limit");
			deliver(mon, [], `Monitor auto-stopped: more than ${rateLimitEvents} events in ${Math.round(rateWindowMs / 1000)}s. Restart it with a more selective filter. Full output: ${mon.logPath}`, "rate-limit");
		}
	}

	function scheduleFlush(mon: MonitorProc): void {
		if (mon.flushTimer === undefined) {
			mon.flushTimer = setTimeout(() => flush(mon), batchMs);
		}
	}

	/** Request termination. The close handler does the cleanup and exit event. */
	function terminate(mon: MonitorProc, reason: StopReason): void {
		if (mon.stopReason !== undefined) return;
		mon.stopReason = reason;
		if (mon.flushTimer !== undefined) clearTimeout(mon.flushTimer);
		mon.flushTimer = undefined;
		mon.pending = [];
		if (mon.pid !== undefined) killProcessTree(mon.pid);
	}

	function stopAll(reason: StopReason): void {
		for (const mon of [...monitors.values()]) terminate(mon, reason);
	}

	function startMonitor(cwd: string, command: string, description: string, persistent: boolean, timeoutSeconds: number): MonitorProc {
		mkdirSync(logDir, { recursive: true });
		const id = nextId++;
		const logPath = join(logDir, `monitor-${process.pid}-${id}.log`);
		const log = createWriteStream(logPath, { flags: "a" });
		log.on("error", () => {});
		log.write(`# monitor #${id}: ${description}\n# command: ${command}\n`);

		const shellConfig = getShellConfig();
		const commandFromStdin = shellConfig.commandTransport === "stdin";
		const child = spawn(shellConfig.shell, commandFromStdin ? shellConfig.args : [...shellConfig.args, command], {
			cwd,
			detached: process.platform !== "win32",
			env: getShellEnv(),
			stdio: [commandFromStdin ? "pipe" : "ignore", "pipe", "pipe"],
			windowsHide: true,
		});
		if (commandFromStdin) {
			child.stdin?.on("error", () => {});
			child.stdin?.end(command);
		}
		if (child.pid) trackDetachedChildPid(child.pid);

		const mon: MonitorProc = {
			id,
			description,
			command,
			child,
			pid: child.pid,
			logPath,
			log,
			lineCarry: "",
			pending: [],
			flushTimer: undefined,
			timeoutTimer: undefined,
			eventTimes: [],
			eventCount: 0,
			startedAt: Date.now(),
			persistent,
			timeoutSeconds,
			stopReason: undefined,
		};
		monitors.set(id, mon);

		if (!persistent) {
			mon.timeoutTimer = setTimeout(() => terminate(mon, "timeout"), timeoutSeconds * 1000);
		}

		child.stdout?.on("data", (chunk: Buffer) => {
			const text = chunk.toString("utf8");
			mon.log.write(text);
			if (mon.stopReason !== undefined) return;
			const split = splitLines(mon.lineCarry, text);
			mon.lineCarry = split.rest;
			for (const line of split.lines) {
				if (line.trim() !== "") mon.pending.push(line);
			}
			if (mon.pending.length > 0) scheduleFlush(mon);
		});
		child.stderr?.on("data", (chunk: Buffer) => {
			mon.log.write(chunk.toString("utf8"));
		});
		child.on("error", (error) => {
			mon.log.write(`\n# spawn error: ${error.message}\n`);
		});
		child.on("close", (code) => {
			if (mon.timeoutTimer !== undefined) clearTimeout(mon.timeoutTimer);
			if (mon.flushTimer !== undefined) clearTimeout(mon.flushTimer);
			if (mon.pid !== undefined) untrackDetachedChildPid(mon.pid);
			monitors.delete(mon.id);
			mon.log.end(`\n# closed (exit code ${code ?? "?"})\n`);
			// Manual stops are acknowledged by the tool result and session teardown has
			// no conversation to speak into; everything else gets a final event so
			// silence is never mistaken for "still running".
			if (mon.stopReason === "manual" || mon.stopReason === "session" || mon.stopReason === "error") return;
			if (mon.lineCarry.trim() !== "") mon.pending.push(mon.lineCarry);
			const capped = capEventLines(mon.pending, MAX_EVENT_LINES, MAX_LINE_CHARS);
			const note =
				mon.stopReason === "timeout"
					? `Monitor timed out after ${mon.timeoutSeconds}s and was killed. Full output: ${mon.logPath}`
					: mon.stopReason === "rate-limit"
						? undefined
						: `Monitor exited with code ${code ?? "?"}. Full output: ${mon.logPath}`;
			if (note !== undefined) deliver(mon, capped.lines, note, mon.stopReason ?? "exit");
		});

		return mon;
	}

	pi.on("session_before_switch", async () => stopAll("session"));
	pi.on("session_before_fork", async () => stopAll("session"));
	pi.on("session_shutdown", async () => stopAll("session"));

	pi.registerCommand("monitors", {
		description: "List active background monitors",
		handler: async (_args, ctx) => {
			const rows = [...monitors.values()].map((mon) => formatMonitorRow(mon, Date.now()));
			if (ctx.hasUI) {
				ctx.ui.notify(rows.length > 0 ? rows.join("\n") : "No active monitors", "info");
			}
		},
	});

	pi.registerTool({
		name: "monitor",
		label: "Monitor",
		description:
			'Watch a long-running process in the background. Actions: start spawns a shell command whose stdout lines are injected into the conversation as [monitor #N] events (lines within 200ms are batched into one event; stderr goes only to the log file); stop kills a monitor by id; list shows active monitors. Use an unbounded command (tail -f, inotifywait -m, a polling while-true loop) to be notified on every occurrence, or a command that exits when a condition holds (until grep -q ...; do sleep 1; done) for a single completion event. Every pipe stage must flush per line (grep needs --line-buffered). Filter to exactly the lines worth reacting to — cover failure signatures too, not just success — because monitors emitting more than 20 events per minute are auto-stopped. Non-persistent monitors are killed after timeoutSeconds (default 300).',
		promptSnippet: "monitor: watch background processes; their stdout lines arrive as events in the conversation",
		promptGuidelines: [
			"Do not block bash on long-running or watch-style commands (dev servers, tail -f, polling a build/CI/deploy). Start a monitor instead and keep working — its stdout lines reach you automatically as [monitor #N] events, and you can read the log file for full output.",
			"When a monitor watches a job for an outcome, make its filter match every terminal state (failure signatures, crashes, non-zero exits), not just the success marker — a success-only filter stays silent when the process dies, and silence looks identical to still-running.",
		],
		parameters: Type.Object({
			action: StringEnum(["start", "stop", "list"] as const),
			command: Type.Optional(Type.String({ description: "Shell command to run (start). Each stdout line becomes an event; exit ends the monitor." })),
			description: Type.Optional(Type.String({ description: "Short label shown with every event (start), e.g. 'errors in build.log'" })),
			timeoutSeconds: Type.Optional(Type.Number({ description: "Kill the monitor after this many seconds (start; default 300, max 3600). Ignored when persistent." })),
			persistent: Type.Optional(Type.Boolean({ description: "Run until stopped or the session ends (start). Use for session-length watches." })),
			id: Type.Optional(Type.Number({ description: "Monitor id (stop)" })),
		}),
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			if (params.action === "start") {
				if (!params.command || !params.description) throw new Error("start requires command and description");
				const timeoutSeconds = Math.min(Math.max(1, params.timeoutSeconds ?? DEFAULT_TIMEOUT_SECONDS), MAX_TIMEOUT_SECONDS);
				const mon = startMonitor(ctx.cwd, params.command, params.description, params.persistent ?? false, timeoutSeconds);
				const lifetime = mon.persistent ? "persistent (runs until stopped or the session ends)" : `killed after ${timeoutSeconds}s unless it exits first`;
				return {
					content: [
						{
							type: "text",
							text: `Monitor #${mon.id} started (pid ${mon.pid ?? "?"}), ${lifetime}. stdout lines will arrive as [monitor #${mon.id}] events; full stdout+stderr log: ${mon.logPath}`,
						},
					],
					details: { id: mon.id, pid: mon.pid, logPath: mon.logPath },
				};
			}
			if (params.action === "stop") {
				if (params.id === undefined) throw new Error("stop requires id");
				const mon = monitors.get(params.id);
				if (!mon) throw new Error(`No active monitor #${params.id}`);
				terminate(mon, "manual");
				return {
					content: [
						{
							type: "text",
							text: `Monitor #${mon.id} stopped after ${mon.eventCount} events. Full output: ${mon.logPath}`,
						},
					],
					details: { id: mon.id, logPath: mon.logPath },
				};
			}
			const rows = [...monitors.values()].map((mon) => formatMonitorRow(mon, Date.now()));
			return {
				content: [{ type: "text", text: rows.length > 0 ? rows.join("\n") : "No active monitors." }],
				details: { count: rows.length },
			};
		},
	});
}

export default function monitorExtension(pi: ExtensionAPI): void {
	createMonitorExtension(pi);
}
