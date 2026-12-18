//! SolidCraft's MCP server run inside the app, for an API agent where `solidcraft-cli` can't be
//! started (iPadOS can't start programs). It is the server `solidcraft-cli mcp --connect` runs,
//! with the same tools and folder limits, but its tool calls go straight to the chat's own
//! endpoint channel instead of over the loopback port: they pass the same gate, limits and
//! approvals ([`super::pump_tools`]), and nothing listens on the network.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use serde_json::{Value, json};

use super::process::AgentProcess;
use super::transport::FromAgent;
use crate::ControlRequest;

type Factory = fn(Sender<ControlRequest>, Arc<dyn Fn() + Send + Sync>) -> Box<dyn FnMut(&str) -> Option<String>>;
static SERVER: std::sync::OnceLock<Factory> = std::sync::OnceLock::new();

/// Native hosts install `solidcraft_mcp::in_app_server` at startup for API and remote ACP agents.
pub fn install_in_app_server(factory: Factory) {
    let _ = SERVER.set(factory);
}

/// The MCP server on a thread, talking JSON-RPC lines like the `solidcraft-cli mcp` program would.
pub fn start(tools: Sender<ControlRequest>, wake: Arc<dyn Fn() + Send + Sync>) -> Option<AgentProcess> {
    let factory = *SERVER.get()?;
    Some(AgentProcess::in_thread(move |lines: Receiver<String>, out: Sender<FromAgent>| {
        let mut server = factory(tools, wake.clone());
        for line in lines {
            if let Some(reply) = server(&line) {
                if out.send(FromAgent::Line(reply)).is_err() {
                    return;
                }
                wake();
            }
        }
    }))
}

/// MCP-over-ACP (ACP RFD `mcp-over-acp`): SolidCraft's tools offered to a remote agent over its own
/// ACP connection. Each `mcp/message` request from the agent is handed to the server here and its
/// MCP outcome goes back in the request's result as the RFD carries it: `{"result": …}`, or
/// `{"error": …}` for an MCP error.
pub struct AcpTools {
    pub server_id: String,
    server: AgentProcess,
    next: u64,
    /// Our id for a request in the server → the agent's outer request id.
    waiting: HashMap<u64, Value>,
}

/// ACP's code for a server registration that isn't there (RFD `mcp-over-acp`).
pub const UNKNOWN_SERVER: i64 = -32002;

impl AcpTools {
    pub fn start(tools: Sender<ControlRequest>, wake: Arc<dyn Fn() + Send + Sync>, server_id: String) -> Option<AcpTools> {
        let server = start(tools, wake)?;
        // The RFD has no MCP handshake: the agent sends tool requests straight away. The server
        // here wants one, so it gets it before anything else (its reply is skipped: id 0).
        server.send(&json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
            "protocolVersion": solidcraft_mcp_server::PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "acp", "version": "1"}
        }}));
        server.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        Some(AcpTools { server_id, server, next: 0, waiting: HashMap::new() })
    }

    /// One `mcp/message` from the agent. A malformed one, or one for another server, is answered
    /// at once (returned); a request otherwise waits for the server ([`Self::poll`]).
    pub fn message(&mut self, rpc: Option<Value>, params: &Value) -> Option<Value> {
        let field = |k: &str| params.get(k).and_then(Value::as_str);
        let error = |rpc: Option<Value>, code: i64, m: &str| rpc.map(|id| super::acp::reply_error(id, code, m));
        if field("serverId") != Some(self.server_id.as_str()) {
            return error(rpc, UNKNOWN_SERVER, "no such MCP server on this connection");
        }
        let Some(method) = field("method") else { return error(rpc, super::acp::INVALID_PARAMS, "mcp/message needs a method") };
        let inner = params.get("params").cloned().filter(|p| !p.is_null()).unwrap_or(json!({}));
        match rpc {
            Some(rpc) => {
                self.next += 1;
                self.waiting.insert(self.next, rpc);
                self.server.send(&json!({"jsonrpc": "2.0", "id": self.next, "method": method, "params": inner}));
            }
            None => self.server.send(&json!({"jsonrpc": "2.0", "method": method, "params": inner})),
        }
        None
    }

    /// Replies to send to the agent for requests the server has answered.
    pub fn poll(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        while let Ok(FromAgent::Line(line)) = self.server.from_agent.try_recv() {
            let Ok(v) = serde_json::from_str::<Value>(line.trim()) else { continue };
            let Some(rpc) = v.get("id").and_then(Value::as_u64).and_then(|id| self.waiting.remove(&id)) else { continue };
            // The RFD's carrier: the MCP outcome inside the ACP result, `{result}` or `{error}`.
            let outcome = match v.get("error") {
                Some(e) => json!({"error": e}),
                None => json!({"result": v.get("result").cloned().unwrap_or(json!({}))}),
            };
            out.push(super::acp::reply(rpc, outcome));
        }
        out
    }

    pub fn shutdown(&mut self) {
        self.server.shutdown(false);
    }
}
