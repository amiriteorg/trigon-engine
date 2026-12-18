//! In-process MCP for a window's agent chat. The window still gates each control request.

use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::Duration;

use serde_json::{Value, json};
use solidcraft_control::ControlRequest;

/// Create one scoped MCP session on the chat worker thread, without a loopback listener.
pub fn in_app_server(tools: Sender<ControlRequest>, wake: Arc<dyn Fn() + Send + Sync>) -> Box<dyn FnMut(&str) -> Option<String>> {
    let backend = InAppBackend { tools, wake };
    let mut server = super::Server::new(Box::new(backend)).with_path_scope(Some(super::agent_scope(Vec::new())));
    Box::new(move |line| server.handle_line(line))
}

/// How long one call may wait for the window: as long as the chat's own endpoint lets a request
/// wait (a person may be deciding on it).
const WAIT: Duration = Duration::from_secs(3600);

/// Tool calls answered by this window through the chat's endpoint channel.
struct InAppBackend {
    tools: Sender<ControlRequest>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl super::Backend for InAppBackend {
    fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let mut params = params;
        // The window confines the files this request reaches to the agent's folders, as for a
        // request on the loopback port (Remote does the same).
        if let (Some(scope), Some(o)) = (solidcraft_engine::io::vfs::current_scope(), params.as_object_mut()) {
            o.insert("allow_paths".into(), json!(scope.roots().iter().map(|r| r.to_string_lossy()).collect::<Vec<_>>()));
        }
        let (req, reply) = ControlRequest::new(method, params);
        self.tools.send(req).map_err(|_| "the SolidCraft window closed".to_string())?;
        (self.wake)();
        let v = reply.recv_timeout(WAIT).map_err(|_| format!("`{method}` got no answer from the SolidCraft window"))?;
        if v.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(v.get("result").cloned().unwrap_or(Value::Null))
        } else {
            Err(v.get("error").and_then(Value::as_str).unwrap_or("error").to_string())
        }
    }
    fn has_ui(&self) -> bool {
        true
    }
    fn describe(&self) -> String {
        // The skills tell a bridged session from a headless one by "connected to the SolidCraft app".
        "connected to the SolidCraft app in this window (the user watches the viewport)".into()
    }
}
