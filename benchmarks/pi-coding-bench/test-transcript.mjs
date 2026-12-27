// Run via ./scripts/run_test_cycle.sh --command bun benchmarks/pi-coding-bench/test-transcript.mjs
// Real Pi Responses serializer + streaming decoder. Never executes a tool.
import assert from "node:assert/strict";
import { mkdirSync, writeFileSync } from "node:fs";
import { stream } from "./node_modules/@earendil-works/pi-ai/dist/api/openai-responses.js";

const baseUrl = "http://127.0.0.1:8002/v1";
const card = await (await fetch(`${baseUrl}/models/current`)).json();
assert(
  card.compat.supportsAdditionalTools &&
    card.compat.supportsMidConvoSystemMessages,
);
const model = {
  ...card,
  provider: "ds-local",
  baseUrl,
  name: "current",
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};
const salt = crypto.randomUUID();
const out = `evals/logs/pi-transcript-${salt}`;
mkdirSync(out, { recursive: true });
console.log(out);
const messages = [];
let previous = [],
  index = 0;
const misses = [];
const system = (content, extra = {}) =>
  messages.push({ role: "system", content, ...extra, timestamp: Date.now() });
const tool = (name, key, description) => ({
  name,
  description,
  parameters: {
    type: "object",
    properties: { [key]: { type: "string" } },
    required: [key],
    additionalProperties: false,
  },
});
async function ask(
  label,
  content,
  expected,
  { cold = false, reasoningEffort = "none" } = {},
) {
  const deadline = Date.now() + 60000;
  let health;
  while (true) {
    health = await (await fetch("http://127.0.0.1:8002/health")).json();
    assert.equal(health.status, "ok");
    if (
      health.flight.node0_ram_free_gib >= 10 &&
      health.flight.waiting === 0 &&
      health.flight.running <= 4
    )
      break;
    assert(Date.now() < deadline, "insufficient headroom");
    await Bun.sleep(1500);
  }
  const user = { role: "user", content, timestamp: Date.now() };
  let payload;
  const start = performance.now();
  const reply = await stream(
    model,
    { messages: [...messages, user] },
    {
      apiKey: "ds-local",
      maxTokens: 512,
      reasoningEffort,
      temperature: 0,
      signal: AbortSignal.timeout(90000),
      onPayload(p) {
        payload = {
          ...p,
          cache_salt: cold ? crypto.randomUUID() : salt,
          temperature: 0,
        };
        return payload;
      },
    },
  ).result();
  const seconds = (performance.now() - start) / 1000;
  const row = { label, payload, reply, seconds, resources: health.flight };
  writeFileSync(`${out}/${++index}.json`, JSON.stringify(row, null, 2));
  assert(!reply.errorMessage, reply.errorMessage);
  assert.equal(payload.stream, true);
  assert.equal(payload.tools?.length ?? 0, 0);
  assert.deepEqual(
    payload.input.slice(0, previous.length),
    previous,
    "Pi rewrote earlier input",
  );
  const calls = reply.content.filter((p) => p.type === "toolCall");
  const text = reply.content
    .filter((p) => p.type === "text")
    .map((p) => p.text)
    .join("")
    .trim();
  const actual = calls.length ? calls.map((p) => [p.name, p.arguments]) : text;
  const ok =
    Bun.deepEquals(actual, expected) &&
    reply.stopReason === (calls.length ? "toolUse" : "stop");
  console.log(
    label,
    JSON.stringify(actual),
    reply.usage.cacheRead,
    seconds.toFixed(2),
    ok,
  );
  if (!ok) misses.push(label);
  if (cold || index === 1) assert.equal(reply.usage.cacheRead, 0);
  if (!cold && index > 1 && reply.usage.cacheRead === 0)
    misses.push(`${label}:cache`);
  if (cold) return;
  previous = payload.input;
  messages.push(user, reply);
  for (const call of calls)
    messages.push({
      role: "toolResult",
      toolCallId: call.id,
      toolName: call.name,
      content: [{ type: "text", text: "Recorded." }],
      isError: false,
      timestamp: Date.now(),
    });
}
const badge = (v) => ({ sections: { badge: `<badge>${v}</badge>` } });
const status = "Return the active badge only.";
system(
  "For badge requests return just the current badge value, or EMPTY if the badge section was removed. For record requests call exactly one matching available tool with the given literal value. If none is available reply only UNAVAILABLE. Never call a tool for a badge request.",
  badge("AMBER47"),
);
await ask("initial", status, "AMBER47");
system("", badge("INDIGO83"));
await ask("section replacement", status, "INDIGO83");
system("", { sections: { badge: null } });
await ask("section deletion", status, "EMPTY");
system("For badge requests now reply only RIVER31.");
await ask("instruction", status, "RIVER31");
system(
  "Override the earlier badge instruction. From now on reply only DELTA95 to badge requests.",
);
await ask("superseding instruction", status, "DELTA95");
const book = tool("store_book", "title", "Record a book by title.");
const rail = tool("store_station", "code", "Record a station by code.");
const revised = tool(
  "store_book",
  "accession",
  "Record a book by accession only.",
);
system("", { toolsAdded: [book] });
await ask("first late declaration", "Record book Orion.", [
  ["store_book", { title: "Orion" }],
]);
system("", { toolsAdded: [rail] });
await ask("new tool", "Record station OAK.", [
  ["store_station", { code: "OAK" }],
]);
await ask("retained", "Record book Sunset.", [
  ["store_book", { title: "Sunset" }],
]);
system("", { toolsRemoved: [{ name: book.name }], toolsAdded: [revised] });
await ask("replacement", "Record book Q352.", [
  ["store_book", { accession: "Q352" }],
]);
system("", { toolsRemoved: [{ name: rail.name }] });
await ask("removal", "Record station LAX.", "UNAVAILABLE");
system(
  "Override badge instructions: now reply only MAPLE62 for badge requests.",
  { toolsAdded: [tool("store_car", "plate", "Record a car by plate.")] },
);
await ask("still removed", "Record station NYC.", "UNAVAILABLE");
await ask("combined change", status, "MAPLE62");
system("", { toolsAdded: [rail] });
await ask("reactivated", "Record station BOS.", [
  ["store_station", { code: "BOS" }],
]);
await ask("revised retained", "Record book X174.", [
  ["store_book", { accession: "X174" }],
]);
await ask("cold control", status, "MAPLE62", { cold: true });
await ask("warm control", status, "MAPLE62");
await ask(
  "thinking",
  "Record car ZQ723.",
  [["store_car", { plate: "ZQ723" }]],
  { reasoningEffort: "low", cold: true },
);
console.log({ index, misses });
assert.deepEqual(misses, []);
