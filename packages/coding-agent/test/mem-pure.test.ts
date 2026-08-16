import { parse as parseYaml } from "yaml";
import { describe, expect, it } from "vitest";
import {
	activeRejectionTokens,
	deriveSummary,
	deriveTitle,
	forceHeadroom,
	frontmatter,
	indexEntryLines,
	isForcedCompaction,
	isSafeRecordPath,
	nextSequence,
	parseRipgrepHits,
	parseSummary,
	shouldAsk,
	slugifyTitle,
	sortGrepHits,
	summaryTokenBudget,
} from "../src/extensions/mem/pure.ts";

describe("mem pure helpers", () => {
	it("derives title and summary while skipping Markdown headings", () => {
		const body = "## Intent\n\n## Current Work\n\nImplemented src/cache.ts safely.\n";
		expect(deriveTitle(body)).toBe("Implemented src/cache.ts safely.");
		expect(slugifyTitle(deriveTitle(body))).toBe("implemented-src-cache-ts-safely");
	});

	it("prefers a non-conclusion line for the summary", () => {
		const body = "## Conclusions\nREJECTED: old API — failed\nGOTCHA: hidden behavior\n\n## Open\nVerify tests tomorrow.";
		expect(deriveSummary(body)).toBe("Verify tests tomorrow.");
	});

	it("chooses the smallest free positive integer as the sequence", () => {
		expect(nextSequence(["1_first.md", "3_third.md", "not-a-record.md"])).toBe(2);
		expect(nextSequence(["2_second.md"])).toBe(1);
	});

	it("round-trips colons and quotes through frontmatter YAML", () => {
		const summary = 'Fix parser: preserve "quoted: value" and backslash \\';
		const rendered = frontmatter({ date: "2026-08-15T12:00:00.000Z", session: "12345678", summary, files: ['src/a:"b".ts'] });
		const parsed = parseYaml(rendered.slice(4, -3)) as { summary: string; files: string[] };
		expect(parsed.summary).toBe(summary);
		expect(parsed.files).toEqual(['src/a:"b".ts']);
	});

	it("sorts grep hits oldest to newest, then by sequence and line", () => {
		const sorted = sortGrepHits([
			{ file: "2026/08/16/1_b.md", date: "2026-08-16", sequence: 1, line: 2, text: "b" },
			{ file: "2026/08/15/2_a.md", date: "2026-08-15", sequence: 2, line: 4, text: "a2" },
			{ file: "2026/08/15/1_a.md", date: "2026-08-15", sequence: 1, line: 8, text: "a1" },
		]);
		expect(sorted.map((hit) => hit.text)).toEqual(["a1", "a2", "b"]);
	});

	it("scales the force floor with the reserve, not with the window", () => {
		expect(forceHeadroom(16_384, undefined)).toBe(8_192);
		expect(forceHeadroom(65_536, undefined)).toBe(32_768);
		expect(forceHeadroom(16_384, 30_000)).toBe(30_000); // an explicit floor wins
		expect(forceHeadroom(0, undefined)).toBe(0);
	});

	it("keeps a rejection active until a compaction clears it", () => {
		const reject = '{"session":"s1","reason":"threshold","action":"rejected","tokens":255616}';
		const throttle = '{"session":"s1","reason":"threshold","action":"throttled","tokens":258000}';
		const compact = '{"session":"s1","reason":"threshold","action":"automatic","tokens":263808}';
		const smoke = '{"session":"s1","reason":"manual-smoke","action":"accepted","tokens":1000}';
		expect(activeRejectionTokens(reject, "s1")).toBe(255_616);
		// Throttles are the reused answer, not a new one.
		expect(activeRejectionTokens(`${reject}\n${throttle}\n${throttle}`, "s1")).toBe(255_616);
		// A completed compaction starts a fresh cycle.
		expect(activeRejectionTokens(`${reject}\n${throttle}\n${compact}`, "s1")).toBeUndefined();
		// A smoke test compacts nothing.
		expect(activeRejectionTokens(`${reject}\n${smoke}`, "s1")).toBe(255_616);
		// Other sessions do not leak.
		expect(activeRejectionTokens(reject, "s2")).toBeUndefined();
		expect(activeRejectionTokens("", "s1")).toBeUndefined();
	});

	it("always offers at the trigger and waits a full interval after a rejection", () => {
		expect(shouldAsk(200_000, undefined, 100_000)).toBe(true);
		expect(shouldAsk(299_999, 200_000, 100_000)).toBe(false);
		expect(shouldAsk(300_000, 200_000, 100_000)).toBe(true);
	});

	it("leaves the summary budget uncapped unless the provider default would not fit", () => {
		// 272000 window, 128000 max output.
		expect(summaryTokenBudget(undefined, 272_000, 128_000, 10_000)).toBeUndefined();
		expect(summaryTokenBudget(undefined, 272_000, 128_000, 220_000)).toBe(49_952);
		expect(summaryTokenBudget(undefined, 272_000, 128_000, 271_000)).toBe(2_048);
		expect(summaryTokenBudget(undefined, 0, 128_000, 10_000)).toBeUndefined();
		expect(summaryTokenBudget(8_192, 272_000, 128_000, 10_000)).toBe(8_192);
	});

	it("forces compaction once headroom reaches the floor", () => {
		// 272000 window, threshold fires at 16384 headroom, floor at 8192.
		expect(isForcedCompaction(272_000, 255_616, 8_192)).toBe(false);
		expect(isForcedCompaction(272_000, 263_808, 8_192)).toBe(true);
		expect(isForcedCompaction(272_000, 271_000, 8_192)).toBe(true);
		expect(isForcedCompaction(0, 1_000, 8_192)).toBe(true);
	});

	it("parses ripgrep output into dated hits and keeps colons in matched text", () => {
		const hits = parseRipgrepHits("./2026/08/15/2_a.md:7:REJECTED: torch.compile — fails\n./2026/08/16/1_b.md:3:GOTCHA: x\n\n");
		expect(hits).toEqual([
			{ file: "2026/08/15/2_a.md", line: 7, text: "REJECTED: torch.compile — fails", date: "2026-08-15", sequence: 2 },
			{ file: "2026/08/16/1_b.md", line: 3, text: "GOTCHA: x", date: "2026-08-16", sequence: 1 },
		]);
	});

	it("excludes header prose from index entry lines", () => {
		const index = "# Work Record Index\n\n> Retrieval rule: read the earliest record.\n\nRecords are appended oldest to newest.\n\n2026-08-15T12:00:00.000Z [a](2026/08/15/1_a.md) — s — files: x\n";
		expect(indexEntryLines(index)).toEqual(["2026-08-15T12:00:00.000Z [a](2026/08/15/1_a.md) — s — files: x"]);
	});

	it("reads the metadata block and strips it from the body", () => {
		const raw = '## Intent\nDid the thing.\n\n<!-- MEM_META\n{"title":"t","summary":"s","files":["a.ts","a.ts"," "]}\nMEM_META -->';
		const parsed = parseSummary(raw);
		expect(parsed.body).toBe("## Intent\nDid the thing.");
		// Duplicate and blank files are dropped.
		expect(parsed.metadata).toEqual({ title: "t", summary: "s", files: ["a.ts"] });
	});

	it("falls back to derivation when the metadata block is unusable", () => {
		expect(parseSummary("## Intent\nDid the thing.").metadata).toEqual({ title: "Did the thing.", summary: "Did the thing.", files: [] });
		// A corrupt JSON payload must not lose the body that surrounds it.
		const broken = parseSummary("## Intent\nDid the thing.\n\n<!-- MEM_META\n{not json\nMEM_META -->");
		expect(broken.body).toBe("## Intent\nDid the thing.");
		expect(broken.metadata.title).toBe("Did the thing.");
		expect(() => parseSummary("   ")).toThrow(/Summary body was empty/);
	});

	it("rejects path traversal and absolute paths", () => {
		const root = "/tmp/project/mem";
		expect(isSafeRecordPath(root, "2026/08/15/1_ok.md")).toBe(true);
		expect(isSafeRecordPath(root, "../secrets.md")).toBe(false);
		expect(isSafeRecordPath(root, "/etc/passwd.md")).toBe(false);
		expect(isSafeRecordPath(root, "2026/08/15/not-markdown.txt")).toBe(false);
	});
});
