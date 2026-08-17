import { describe, expect, it } from "vitest";
import { capEventLines, formatEventText, formatMonitorRow, pruneWindow, splitLines } from "../src/extensions/monitor/pure.ts";

describe("monitor splitLines", () => {
	it("splits complete lines and carries the partial tail", () => {
		const first = splitLines("", "one\ntwo\npar");
		expect(first.lines).toEqual(["one", "two"]);
		expect(first.rest).toBe("par");
		const second = splitLines(first.rest, "tial\n");
		expect(second.lines).toEqual(["partial"]);
		expect(second.rest).toBe("");
	});

	it("strips trailing carriage returns", () => {
		expect(splitLines("", "a\r\nb\r\n").lines).toEqual(["a", "b"]);
	});

	it("returns no lines for a chunk without newline", () => {
		const split = splitLines("", "no newline yet");
		expect(split.lines).toEqual([]);
		expect(split.rest).toBe("no newline yet");
	});
});

describe("monitor capEventLines", () => {
	it("keeps everything under the caps", () => {
		expect(capEventLines(["a", "b"], 10, 100)).toEqual({ lines: ["a", "b"], dropped: 0 });
	});

	it("drops lines beyond maxLines and reports the count", () => {
		const capped = capEventLines(["1", "2", "3", "4"], 2, 100);
		expect(capped.lines).toEqual(["1", "2"]);
		expect(capped.dropped).toBe(2);
	});

	it("truncates overlong lines with a marker", () => {
		const capped = capEventLines(["x".repeat(50)], 10, 10);
		expect(capped.lines[0]).toBe(`${"x".repeat(10)} [line truncated]`);
	});
});

describe("monitor pruneWindow", () => {
	it("appends the new timestamp and drops entries outside the window", () => {
		expect(pruneWindow([0, 500, 900], 1000, 500)).toEqual([900, 1000]);
	});

	it("keeps everything inside the window", () => {
		expect(pruneWindow([10, 20], 30, 1000)).toEqual([10, 20, 30]);
	});
});

describe("monitor formatEventText", () => {
	it("renders header, lines, and note", () => {
		expect(formatEventText(3, "build errors", ["ERR a", "ERR b"], "note")).toBe("[monitor #3: build errors]\nERR a\nERR b\nnote");
	});

	it("omits empty sections", () => {
		expect(formatEventText(1, "d", [])).toBe("[monitor #1: d]");
		expect(formatEventText(1, "d", [], "exited")).toBe("[monitor #1: d]\nexited");
	});
});

describe("monitor formatMonitorRow", () => {
	it("summarizes a monitor", () => {
		const row = formatMonitorRow(
			{ id: 2, description: "watch log", pid: 123, startedAt: 0, eventCount: 5, persistent: true, logPath: "/tmp/m.log" },
			10_000,
		);
		expect(row).toBe("#2 (pid 123, persistent, up 10s, 5 events): watch log — log: /tmp/m.log");
	});
});
