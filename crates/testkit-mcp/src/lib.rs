//! The app's own MCP server for tests of the agent chat that run without the desktop app. A crate of
//! its own, and not a feature of `solidcraft-testkit`: that one is in the tests of the crates the
//! engine is built on, where the whole engine beside them makes `String + &String` ambiguous
//! (`smartstring`, which the script engine brings, can be added to a `String` too).

#[cfg(not(target_arch = "wasm32"))]
pub use solidcraft_mcp::in_app_server;
