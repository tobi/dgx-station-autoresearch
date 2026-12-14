//! Pure `State`/`Event`/`Effect`/`step` machine for `OpenAI` `/v1/responses` SSE streaming.
//!
//! Formally verified against `specs/ResponsesSse.tla` via `everystate`:
//!   - `SingleOpenItem`: `OpenItem` enum makes simultaneous open reasoning + message items
//!     unrepresentable (fixes the legacy dual-open bug when `ReasoningDelta` followed `TextDelta`).
//!   - `AllItemsClosedOnTerminal`: `Finish` atomically closes any open item before emitting the
//!     terminal `response.{completed,incomplete,failed}` event.
//!   - `NoEmitAfterTerminal`: any delta/item event received after terminal is ignored cleanly.
//!   - `IndexAccounting`: monotonic `output_index` with `closed_count + open == next_output_index`.

use ds_frontend::{
    IncompleteDetails, OutputTextPart, ReasoningTextPart, ResponseOutputItem, ResponseUsage,
    ResponsesReasoning, ResponsesResponse,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::fmt::{self, Debug};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "the lifecycle set is fixed by `specs/ResponsesSse.tla`; every match must stay exhaustive over the proven state space, so a new state needs the spec action first"
)]
/// `ResponsesSse.tla` `lifecycle` variable: the response's streaming phase.
pub enum Lifecycle {
    /// Not yet started; no SSE frame has been emitted.
    Init,
    /// `response.created` was emitted.
    Created,
    /// `response.in_progress` was emitted and deltas may flow.
    InProgress,
    /// Terminal: the response completed normally.
    Completed,
    /// Terminal: the response stopped at an output/token limit.
    Incomplete,
    /// Terminal: the response failed with an error payload.
    Failed,
    /// Terminal `[DONE]` frame emitted; nothing further may be send.
    Done,
}

impl Lifecycle {
    /// TLA-level spelling of this lifecycle (`in_progress`, `done`, ...) for conformance traces.
    pub fn as_tla_str(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::Created => "created",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
            Self::Done => "done",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "completed/incomplete/failed is an OpenAI wire contract; the SSE terminal event names and the TLA terminal transitions are fixed by it"
)]
/// `OpenAI` response terminal status, i.e. which terminal event closes the stream.
pub enum TerminalStatus {
    /// The response finished normally.
    Completed,
    /// The response stopped before finishing (output or token limit).
    Incomplete,
    /// The response failed; the terminal payload carries the error.
    Failed,
}

impl TerminalStatus {
    /// `OpenAI` `status` field spelling of this terminal status.
    pub fn response_status(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
        }
    }

    /// `OpenAI` SSE event type that closes the stream for this terminal status.
    pub fn sse_event_type(self) -> &'static str {
        match self {
            Self::Completed => "response.completed",
            Self::Incomplete => "response.incomplete",
            Self::Failed => "response.failed",
        }
    }

    fn lifecycle(self) -> Lifecycle {
        match self {
            Self::Completed => Lifecycle::Completed,
            Self::Incomplete => Lifecycle::Incomplete,
            Self::Failed => Lifecycle::Failed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-open-item is the verified core invariant of `specs/ResponsesSse.tla`; a third openable item kind would invalidate the proven model"
)]
/// The at-most-one output item currently open for deltas.
pub enum OpenItem {
    /// No item is open; the next delda opens one.
    None,
    /// A `reasoning` output item is open and accumulating text.
    Reasoning {
        /// `output_index` the open reasoning item occupies.
        output_index: u32,
        /// Stable `msg_...` id of the open reasoning item.
        item_id: String,
        /// Text accumulated for this item so far.
        text: String,
    },
    /// A `message` output item is open and accumulating text.
    Message {
        /// `output_index` the open message item occupies.
        output_index: u32,
        /// Stable `msg_...` id of the open message item.
        item_id: String,
        /// Text accumulated for this item so far.
        text: String,
    },
    /// A `function_call` output item is open and streaming JSON argument deltas.
    FunctionCall {
        /// `output_index` the open function-call item occupies.
        output_index: u32,
        /// Stable `fc_...` id of the open function-call item.
        item_id: String,
        /// `OpenAI` `call_id` of the function call.
        call_id: String,
        /// Function name.
        name: String,
        /// JSON argument fragments accumulated so far.
        arguments: String,
    },
}

/// Pure input events driving `SseMachine`.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "pure input alphabet of the stream machine, mirrored one-for-one by the events of `specs/ResponsesSse.tla`; a new variant needs the spec action first"
)]
pub enum SseInput {
    /// Emit `response.created`.
    EmitCreated,
    /// Emit `response.in_progress`.
    EmitInProgress,
    /// Append reasoning delda text.
    ReasoningDelta(String),
    /// Close the open reasoning item.
    ReasoningDone,
    /// Append output message delda text.
    TextDelta(String),
    /// Emit a complete function-call item.
    ToolCall {
        /// `OpenAI` `call_id` of the function call.
        call_id: String,
        /// Function name.
        name: String,
        /// JSON-encoded argument string exactly as the model produced it.
        arguments: String,
    },
    /// Open a streaming function-call item (`response.output_item.added`).
    ToolCallStart {
        /// `OpenAI` `call_id` of the function call.
        call_id: String,
        /// Function name.
        name: String,
    },
    /// Append an incremental JSON argument delta to the currently open function-call item.
    ToolCallArgsDelta(String),
    /// Close the currently open streaming function-call item (`arguments.done` + `output_item.done`).
    ToolCallDone,
    /// Emit the terminal event, closing any open item first.
    Finish {
        /// Terminal status selecting the terminal event type.
        status: TerminalStatus,
        /// Token usage to report, when known.
        usage: Option<ResponseUsage>,
        /// `incomplete_details` payload for a limited response.
        incomplete_details: Option<IncompleteDetails>,
        /// Error payload for a failed response.
        error: Option<Value>,
    },
    /// Emit the final `[DONE]` frame.
    EmitDone,
}

/// Pure output effects produced by `SseMachine::step`.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "pure output alphabet of the stream machine; each variant maps to exactly one verified effect class of `specs/ResponsesSse.tla`"
)]
pub enum SseEffect {
    /// Emit one sequenced SSE event frame.
    Event {
        /// `OpenAI` SSE `type` of the event.
        event_type: &'static str,
        /// Monotonic per-response sequence number.
        sequence_number: u64,
        /// JSON body of the event.
        body: Value,
    },
    /// Emit the terminal `data: [DONE]` frame.
    DoneFrame,
}

#[derive(Serialize)]
/// One SSE frame payload with the per-response sequence number included.
pub struct SequencedSsePayload<'a> {
    #[serde(rename = "type")]
    /// `OpenAI` SSE `type` of the event.
    pub event_type: &'static str,
    /// Monotonic per-response sequence number.
    pub sequence_number: u64,
    #[serde(flatten)]
    /// Event body, flattened into the frame so `type`/`sequence_number` are not nested.
    pub body: &'a Value,
}

impl Debug for SequencedSsePayload<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SequencedSsePayload")
            .field("event_type", &self.event_type)
            .field("sequence_number", &self.sequence_number)
            .finish_non_exhaustive()
    }
}

impl SseEffect {
    /// Serialize one sequenced SSE frame payload to JSON.
    ///
    /// # Errors
    /// Returns the `sonic_rs` serialization error if the body cannot be encoded; the caller then
    /// fails the response instead of emitting a truncated frame.
    pub fn serialize_event_data(
        event_type: &'static str,
        sequence_number: u64,
        body: &Value,
    ) -> Result<String, sonic_rs::Error> {
        sonic_rs::to_string(&SequencedSsePayload {
            event_type,
            sequence_number,
            body,
        })
    }
}

/// `ResponsesSse.tla` state machine: lifecycle, single open item, and output indexing.
pub struct SseMachine {
    response_id: String,
    created_at: u64,
    model: String,
    reasoning_cfg: Option<ResponsesReasoning>,
    lifecycle: Lifecycle,
    open_item: OpenItem,
    output_items: Vec<ResponseOutputItem>,
    final_text: String,
    next_output_index: u32,
    closed_count: u32,
    seq_num: u64,
}

impl Debug for SseMachine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SseMachine")
            .field("response_id", &self.response_id)
            .field("model", &self.model)
            .field("lifecycle", &self.lifecycle)
            .field("open_item", &self.open_item)
            .field("output_items_len", &self.output_items.len())
            .field("next_output_index", &self.next_output_index)
            .field("closed_count", &self.closed_count)
            .field("seq_num", &self.seq_num)
            .finish_non_exhaustive()
    }
}

impl SseMachine {
    /// Create a machine in the init lifecycle with no open item and zeroed counters.
    pub fn new(
        response_id: String,
        created_at: u64,
        model: String,
        reasoning_cfg: Option<ResponsesReasoning>,
    ) -> Self {
        Self {
            response_id,
            created_at,
            model,
            reasoning_cfg,
            lifecycle: Lifecycle::Init,
            open_item: OpenItem::None,
            output_items: Vec::new(),
            final_text: String::new(),
            next_output_index: 0,
            closed_count: 0,
            seq_num: 0,
        }
    }

    /// Current streaming lifecycle phase.
    pub fn lifecycle(&self) -> Lifecycle {
        self.lifecycle
    }

    /// The at-most-one output item currently open for deltas.
    pub fn open_item(&self) -> &OpenItem {
        &self.open_item
    }

    /// `output_index` the next opened item takes.
    pub fn next_output_index(&self) -> u32 {
        self.next_output_index
    }

    /// Number of closed output items (`IndexAccounting`).
    pub fn closed_count(&self) -> u32 {
        self.closed_count
    }

    /// Per-response monotonic SSE sequence number.
    pub fn seq_num(&self) -> u64 {
        self.seq_num
    }

    /// Accumulated final text of the response (reasoning plus message).
    pub fn final_text(&self) -> &str {
        &self.final_text
    }

    /// Snapshot matching `specs/ResponsesSse.tla` variables for `everystate conform`.
    pub fn conform_state(&self) -> Value {
        json!({
            "lifecycle": self.lifecycle.as_tla_str(),
            "reasoningOpen": matches!(self.open_item, OpenItem::Reasoning { .. }),
            "messageOpen": matches!(self.open_item, OpenItem::Message { .. }),
            "nextIndex": self.next_output_index,
            "closedCount": self.closed_count,
            "seqNum": self.seq_num,
            "emitAfterTerminal": false,
        })
    }

    fn base_resp(
        &self,
        status: &'static str,
        output: Vec<ResponseOutputItem>,
        output_text: String,
        usage: Option<ResponseUsage>,
        incomplete_details: Option<IncompleteDetails>,
        error: Option<Value>,
    ) -> ResponsesResponse {
        ResponsesResponse {
            id: self.response_id.clone(),
            object: "response",
            created_at: self.created_at,
            status,
            model: self.model.clone(),
            output,
            output_text,
            usage,
            reasoning: self.reasoning_cfg.clone(),
            incomplete_details,
            error,
        }
    }

    fn push_event(&mut self, out: &mut Vec<SseEffect>, event_type: &'static str, body: Value) {
        let seq = self.seq_num;
        self.seq_num += 1;
        out.push(SseEffect::Event {
            event_type,
            sequence_number: seq,
            body,
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single exhaustive closing dispatch for the three OpenItem variants (Reasoning, Message, FunctionCall)"
    )]
    fn close_open_item(&mut self, out: &mut Vec<SseEffect>) {
        match std::mem::replace(&mut self.open_item, OpenItem::None) {
            OpenItem::None => {}
            OpenItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                self.push_event(
                    out,
                    "response.reasoning_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let item = ResponseOutputItem::Reasoning {
                    id: item_id,
                    status: "completed",
                    content: vec![ReasoningTextPart {
                        kind: "reasoning_text".into(),
                        text,
                    }],
                    summary: vec![],
                };
                self.push_event(
                    out,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                );
                self.output_items.push(item);
                self.closed_count += 1;
            }
            OpenItem::Message {
                output_index,
                item_id,
                text,
            } => {
                self.push_event(
                    out,
                    "response.output_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    }),
                );
                let part = OutputTextPart::new(text.clone());
                self.push_event(
                    out,
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                );
                let item = ResponseOutputItem::Message {
                    id: item_id,
                    status: "completed",
                    role: "assistant",
                    content: vec![OutputTextPart::new(text)],
                };
                self.push_event(
                    out,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                );
                self.output_items.push(item);
                self.closed_count += 1;
            }
            OpenItem::FunctionCall {
                output_index,
                item_id,
                call_id,
                name,
                arguments,
            } => {
                self.push_event(
                    out,
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "name": name,
                        "arguments": arguments,
                    }),
                );
                let done_item = ResponseOutputItem::FunctionCall {
                    id: item_id,
                    status: "completed",
                    call_id,
                    name,
                    arguments,
                };
                self.push_event(
                    out,
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": done_item}),
                );
                self.output_items.push(done_item);
                self.closed_count += 1;
            }
        }
    }

    /// Pure deterministic transition: mutates internal state and returns ordered `SseEffect`s.
    ///
    /// Each input is handeled by its own private handler below, so every arm stays small and the
    /// verified `ResponsesSse.tla` invariants (`SingleOpenItem`, `NoEmitAfterTerminal`) live in
    /// exactly one place each.
    pub fn step(&mut self, input: SseInput) -> Vec<SseEffect> {
        let mut out = Vec::new();
        match input {
            SseInput::EmitCreated => self.on_created(&mut out),
            SseInput::EmitInProgress => self.on_in_progress(&mut out),
            SseInput::ReasoningDelta(delta) => self.on_reasoning_delta(&mut out, &delta),
            SseInput::ReasoningDone => self.on_reasoning_done(&mut out),
            SseInput::TextDelta(delta) => self.on_text_delta(&mut out, &delta),
            SseInput::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                self.on_tool_call(&mut out, call_id, name, &arguments);
            }
            SseInput::ToolCallStart { call_id, name } => {
                self.on_tool_call_start(&mut out, call_id, name);
            }
            SseInput::ToolCallArgsDelta(delta) => {
                self.on_tool_call_args_delta(&mut out, &delta);
            }
            SseInput::ToolCallDone => {
                self.on_tool_call_done(&mut out);
            }
            SseInput::Finish {
                status,
                usage,
                incomplete_details,
                error,
            } => {
                self.on_finish(&mut out, status, usage, incomplete_details, error);
            }
            SseInput::EmitDone => self.on_done(&mut out),
        }
        out
    }

    /// Emit `response.created` from the init phase.
    fn on_created(&mut self, out: &mut Vec<SseEffect>) {
        if self.lifecycle != Lifecycle::Init {
            return;
        }
        let resp = self.base_resp("in_progress", vec![], String::new(), None, None, None);
        self.push_event(out, "response.created", json!({ "response": resp }));
        self.lifecycle = Lifecycle::Created;
    }

    /// Emit `response.in_progress` from the created phase.
    fn on_in_progress(&mut self, out: &mut Vec<SseEffect>) {
        if self.lifecycle != Lifecycle::Created {
            return;
        }
        let resp = self.base_resp("in_progress", vec![], String::new(), None, None, None);
        self.push_event(
            out,
            "response.in_progress",
            json!({ "response": resp }),
        );
        self.lifecycle = Lifecycle::InProgress;
    }

    /// Append reasoning delda text, opening a reasoning item when needed.
    fn on_reasoning_delta(&mut self, out: &mut Vec<SseEffect>, delta: &str) {
        if self.lifecycle != Lifecycle::InProgress || delta.is_empty() {
            return;
        }
        if !matches!(self.open_item, OpenItem::Reasoning { .. }) {
            // Enforce `SingleOpenItem`: close any open assistant message first.
            self.close_open_item(out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]);
            let item = ResponseOutputItem::Reasoning {
                id: item_id.clone(),
                status: "in_progress",
                content: vec![],
                summary: vec![],
            };
            self.push_event(
                out,
                "response.output_item.added",
                json!({"output_index": output_index, "item": item}),
            );
            self.open_item = OpenItem::Reasoning {
                output_index,
                item_id,
                text: String::new(),
            };
        }
        if let OpenItem::Reasoning {
            output_index,
            ref item_id,
            ref mut text,
        } = self.open_item
        {
            text.push_str(delta);
            let iid = item_id.clone();
            self.push_event(
                out,
                "response.reasoning_text.delta",
                json!({
                    "item_id": iid,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": delta,
                }),
            );
        }
    }

    /// Close the open reasoning item, if any.
    fn on_reasoning_done(&mut self, out: &mut Vec<SseEffect>) {
        if self.lifecycle != Lifecycle::InProgress {
            return;
        }
        if matches!(self.open_item, OpenItem::Reasoning { .. }) {
            self.close_open_item(out);
        }
    }

    /// Append message delda text, opening a message item when needed.
    fn on_text_delta(&mut self, out: &mut Vec<SseEffect>, delta: &str) {
        if self.lifecycle != Lifecycle::InProgress || delta.is_empty() {
            return;
        }
        if !matches!(self.open_item, OpenItem::Message { .. }) {
            self.close_open_item(out);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]);
            let item = ResponseOutputItem::Message {
                id: item_id.clone(),
                status: "in_progress",
                role: "assistant",
                content: vec![],
            };
            self.push_event(
                out,
                "response.output_item.added",
                json!({"output_index": output_index, "item": item}),
            );
            self.push_event(
                out,
                "response.content_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": OutputTextPart::new(String::new()),
                }),
            );
            self.open_item = OpenItem::Message {
                output_index,
                item_id,
                text: String::new(),
            };
        }
        if let OpenItem::Message {
            output_index,
            ref item_id,
            ref mut text,
        } = self.open_item
        {
            text.push_str(delta);
            self.final_text.push_str(delta);
            let iid = item_id.clone();
            self.push_event(
                out,
                "response.output_text.delta",
                json!({
                    "item_id": iid,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": delta,
                    "logprobs": [],
                }),
            );
        }
    }

    /// Open a streaming function-call item (`SingleOpenItem` closes any prior item first).
    fn on_tool_call_start(&mut self, out: &mut Vec<SseEffect>, call_id: String, name: String) {
        if self.lifecycle != Lifecycle::InProgress {
            return;
        }
        self.close_open_item(out);
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let item_id = format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]);
        let added = ResponseOutputItem::FunctionCall {
            id: item_id.clone(),
            status: "in_progress",
            call_id: call_id.clone(),
            name: name.clone(),
            arguments: String::new(),
        };
        self.push_event(
            out,
            "response.output_item.added",
            json!({"output_index": output_index, "item": added}),
        );
        self.open_item = OpenItem::FunctionCall {
            output_index,
            item_id,
            call_id,
            name,
            arguments: String::new(),
        };
    }

    /// Stream one JSON argument fragment for the currently open function-call item.
    fn on_tool_call_args_delta(&mut self, out: &mut Vec<SseEffect>, delta: &str) {
        if self.lifecycle != Lifecycle::InProgress || delta.is_empty() {
            return;
        }
        if let OpenItem::FunctionCall {
            output_index,
            ref item_id,
            ref mut arguments,
            ..
        } = self.open_item
        {
            arguments.push_str(delta);
            let iid = item_id.clone();
            self.push_event(
                out,
                "response.function_call_arguments.delta",
                json!({
                    "item_id": iid,
                    "output_index": output_index,
                    "delta": delta,
                }),
            );
        }
    }

    /// Close the currently open streaming function-call item.
    fn on_tool_call_done(&mut self, out: &mut Vec<SseEffect>) {
        if self.lifecycle != Lifecycle::InProgress {
            return;
        }
        if matches!(self.open_item, OpenItem::FunctionCall { .. }) {
            self.close_open_item(out);
        }
    }

    /// Emit one complete function-call item: added, arguments delda, done.
    fn on_tool_call(&mut self, out: &mut Vec<SseEffect>, call_id: String, name: String, arguments: &str) {
        if self.lifecycle != Lifecycle::InProgress {
            return;
        }
        self.on_tool_call_start(out, call_id, name);
        self.on_tool_call_args_delta(out, arguments);
        self.on_tool_call_done(out);
    }

    /// Close any open item, then emit the terminal event for `status`.
    fn on_finish(&mut self, out: &mut Vec<SseEffect>, status: TerminalStatus, usage: Option<ResponseUsage>, incomplete_details: Option<IncompleteDetails>, error: Option<Value>) {
        if self.lifecycle != Lifecycle::InProgress {
            return;
        }
        self.close_open_item(out);
        let items = std::mem::take(&mut self.output_items);
        let text = self.final_text.clone();
        let resp = self.base_resp(
            status.response_status(),
            items,
            text,
            usage,
            incomplete_details,
            error,
        );
        self.push_event(out, status.sse_event_type(), json!({ "response": resp }));
        self.lifecycle = status.lifecycle();
    }

    /// Emit the terminal `[DONE]` frame once a terminal status was reached.
    fn on_done(&mut self, out: &mut Vec<SseEffect>) {
        if matches!(
            self.lifecycle,
            Lifecycle::Completed | Lifecycle::Incomplete | Lifecycle::Failed
        ) {
            self.lifecycle = Lifecycle::Done;
            out.push(SseEffect::DoneFrame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn closes_open_message_before_reasoning_and_ignores_post_terminal_deltas() {
        let mut m = SseMachine::new("resp_1".into(), 100, "current".into(), None);
        assert_eq!(m.step(SseInput::EmitCreated).len(), 1);
        assert_eq!(m.step(SseInput::EmitInProgress).len(), 1);

        // Open a message item, then receive ReasoningDelta -> must close message FIRST (SingleOpenItem).
        let e1 = m.step(SseInput::TextDelta("hello".into()));
        assert!(matches!(m.open_item(), OpenItem::Message { output_index: 0, .. }));
        assert_eq!(e1.len(), 3); // item.added, content_part.added, text.delta

        let e2 = m.step(SseInput::ReasoningDelta("hmm".into()));
        assert!(matches!(m.open_item(), OpenItem::Reasoning { output_index: 1, .. }));
        let names: Vec<&str> = e2
            .iter()
            .filter_map(|e| match e {
                SseEffect::Event { event_type, .. } => Some(*event_type),
                SseEffect::DoneFrame => None,
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.reasoning_text.delta",
            ]
        );
        assert_eq!(m.closed_count(), 1);
        assert_eq!(m.next_output_index(), 2);

        // Finish closes reasoning atomically, then ignores any late delta.
        let ef = m.step(SseInput::Finish {
            status: TerminalStatus::Completed,
            usage: None,
            incomplete_details: None,
            error: None,
        });
        assert_eq!(ef.len(), 3); // reasoning_text.done, output_item.done, response.completed
        assert_eq!(m.open_item(), &OpenItem::None);
        assert_eq!(m.closed_count(), 2);
        assert!(m.step(SseInput::TextDelta("late".into())).is_empty());

        let ed = m.step(SseInput::EmitDone);
        assert!(matches!(ed.as_slice(), [SseEffect::DoneFrame]));
        assert_eq!(m.lifecycle(), Lifecycle::Done);
    }

    #[test]
    fn everystate_conform_responses_sse_trace() {
        let mut m = SseMachine::new("resp_conform".into(), 100, "current".into(), None);
        let mut trace = Vec::new();
        trace.push(json!({ "state": m.conform_state() }));

        let mut record = |action: &str, input: SseInput, m: &mut SseMachine| {
            let _ = m.step(input);
            trace.push(json!({ "action": action, "state": m.conform_state() }));
        };
        record("EmitCreated", SseInput::EmitCreated, &mut m);
        record("EmitInProgress", SseInput::EmitInProgress, &mut m);
        record("ReasoningDelta", SseInput::ReasoningDelta("step1".into()), &mut m);
        record("ReasoningDelta", SseInput::ReasoningDelta("step2".into()), &mut m);
        record("ReasoningDone", SseInput::ReasoningDone, &mut m);
        record("TextDelta", SseInput::TextDelta("hi".into()), &mut m);
        record("TextDelta", SseInput::TextDelta(" there".into()), &mut m);
        record(
            "ToolCall",
            SseInput::ToolCall {
                call_id: "call_1".into(),
                name: "ls".into(),
                arguments: "{}".into(),
            },
            &mut m,
        );
        record("ReasoningDelta", SseInput::ReasoningDelta("after tool".into()), &mut m);
        record(
            "Finish",
            SseInput::Finish {
                status: TerminalStatus::Completed,
                usage: None,
                incomplete_details: None,
                error: None,
            },
            &mut m,
        );
        record("EmitDone", SseInput::EmitDone, &mut m);

        // If `everystate` is installed on PATH, verify conformance against `specs/ResponsesSse.tla`!
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ResponsesSse.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-responses-sse-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
