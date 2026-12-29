//! Windows-silent subprocess helpers (`CREATE_NO_WINDOW`) so spawning
//! `tempest.exe`, `powershell`, `pi`, or `git` never flashes a terminal window.

use std::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Creates a `std::process::Command` that never allocates a console window on Windows.
pub fn hidden_cmd(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Creates a `tokio::process::Command` that never allocates a console window on Windows.
pub fn hidden_tokio_cmd(program: &str) -> tokio::process::Command {
    #[allow(unused_mut)]
    let mut cmd = tokio::process::Command::new(program);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Stops any running local inference engine processes silently (zero console flash).
pub fn stop_engine_processes() {
    #[cfg(windows)]
    {
        let _ = hidden_cmd("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-Process tempest,basalt,caldera,strata,strata-glimmer,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force",
            ])
            .output();
    }
    #[cfg(not(windows))]
    {
        let _ = hidden_cmd("pkill")
            .args(["-f", "tempest|basalt|llama-server"])
            .output();
    }
}
