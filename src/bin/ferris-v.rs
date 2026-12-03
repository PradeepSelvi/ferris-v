//! CLI binary entrypoint alias for `rv32ima-rs`.

#[path = "../main.rs"]
mod app;

fn main() -> std::process::ExitCode {
    app::main()
}
