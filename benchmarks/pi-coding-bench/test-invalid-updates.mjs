// Raw malformed input is not representable by the Pi SDK. Only send synthetic tools.
import assert from "node:assert/strict";
const tool = {
  type: "function",
  name: "noop",
  description: "No operation",
  parameters: { type: "object", properties: {} },
};
const update = { type: "additional_tools", role: "developer", tools: [tool] };
const cases = [
  ["wrong role", { ...update, role: "user" }],
  ["missing role", { ...update, role: undefined }],
  [
    "ambiguous message",
    { ...update, content: "do not silently drop the tool" },
  ],
  ["missing type", { ...update, type: undefined }],
  ["empty declaration", { ...update, tools: [] }],
  ["blank name", { ...update, tools: [{ ...tool, name: " " }] }],
  ["missing name", { ...update, tools: [{ ...tool, name: undefined }] }],
  ["wrong parameters", { ...update, tools: [{ ...tool, parameters: [] }] }],
  [
    "mixed valid and invalid",
    { ...update, tools: [tool, { ...tool, name: "bad", type: "custom" }] },
  ],
  ["top-level collision", update, { tools: [tool] }],
  ["disabled", update, { tool_choice: "none" }],
];
for (const [label, item, extra] of cases) {
  const res = await fetch("http://127.0.0.1:8002/v1/responses", {
    method: "POST",
    headers: { "content-type": "application/json" },
    signal: AbortSignal.timeout(10000),
    body: JSON.stringify({
      model: "current",
      stream: false,
      max_output_tokens: 16,
      ...extra,
      input: [
        { role: "user", content: "Start" },
        { role: "assistant", content: "OK" },
        item,
        { role: "user", content: "Continue" },
      ],
    }),
  });
  const { error } = await res.json();
  console.log(label, res.status, error?.code);
  assert.equal(res.status, 400);
  assert(["invalid_json", "invalid_additional_tools"].includes(error.code));
}
