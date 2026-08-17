import type { InlineExtension } from "../core/extensions/types.ts";
import agenticSearchExtension from "./agentic-search/index.ts";
import llamaExtension from "./llama/index.ts";
import memExtension from "./mem/index.ts";
import monitorExtension from "./monitor/index.ts";

export const builtInExtensions: InlineExtension[] = [
	{ name: "llama.cpp", factory: llamaExtension, hidden: true },
	{ name: "mem", factory: memExtension },
	{ name: "agentic-search", factory: agenticSearchExtension },
	{ name: "monitor", factory: monitorExtension },
];
