/**
 * Pure helpers for the monitor extension. No I/O, no timers — everything here
 * is deterministic on its inputs so it can be unit-tested directly.
 */

/** Split a stream chunk into complete lines, carrying the trailing partial line forward. */
export function splitLines(carry: string, chunk: string): { lines: string[]; rest: string } {
	const parts = (carry + chunk).split("\n");
	const rest = parts.pop() ?? "";
	return { lines: parts.map((line) => line.replace(/\r$/, "")), rest };
}

/** Cap an event's lines by count and per-line length. `dropped` is how many lines were cut. */
export function capEventLines(
	lines: string[],
	maxLines: number,
	maxLineChars: number,
): { lines: string[]; dropped: number } {
	const kept = lines.slice(0, maxLines).map((line) => (line.length > maxLineChars ? `${line.slice(0, maxLineChars)} [line truncated]` : line));
	return { lines: kept, dropped: Math.max(0, lines.length - maxLines) };
}

/** Record an event timestamp into a sliding window, pruning entries older than windowMs. */
export function pruneWindow(timestamps: number[], now: number, windowMs: number): number[] {
	const pruned = timestamps.filter((t) => now - t < windowMs);
	pruned.push(now);
	return pruned;
}

/**
 * Render one monitor event as message text. The bracket header carries the id and
 * description so the model can tell events from different monitors apart; the body
 * is the batched stdout lines, optionally followed by a status note (exit, timeout...).
 */
export function formatEventText(id: number, description: string, lines: string[], note?: string): string {
	const header = `[monitor #${id}: ${description}]`;
	const parts = [header];
	if (lines.length > 0) parts.push(lines.join("\n"));
	if (note) parts.push(note);
	return parts.join("\n");
}

/** One row of the `list` action / `/monitors` command output. */
export function formatMonitorRow(mon: {
	id: number;
	description: string;
	pid: number | undefined;
	startedAt: number;
	eventCount: number;
	persistent: boolean;
	logPath: string;
}, now: number): string {
	const uptime = Math.max(0, Math.round((now - mon.startedAt) / 1000));
	const lifetime = mon.persistent ? "persistent" : "timed";
	return `#${mon.id} (pid ${mon.pid ?? "?"}, ${lifetime}, up ${uptime}s, ${mon.eventCount} events): ${mon.description} — log: ${mon.logPath}`;
}
