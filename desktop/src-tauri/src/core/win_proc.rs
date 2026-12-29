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

/// Attaches a spawned child process to a process-wide Windows Job Object with
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. When Tempest exits, crashes, or is
/// force-killed via Task Manager, Windows automatically terminates the child.
#[cfg(windows)]
fn attach_raw_handle_to_kill_job(raw_proc: *mut std::ffi::c_void) -> Result<(), String> {
    use std::ffi::c_void;
    use std::sync::Mutex;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: i32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    static JOB_HANDLE: Mutex<Option<usize>> = Mutex::new(None);
    let job = {
        let mut guard = JOB_HANDLE
            .lock()
            .map_err(|e| format!("Job handle mutex poisoned: {e}"))?;
        if let Some(handle) = *guard {
            handle as *mut c_void
        } else {
            let job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
            if job.is_null() {
                return Err(format!("CreateJobObjectW failed (err {})", unsafe {
                    GetLastError()
                }));
            }
            let mut info = JobObjectExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                )
            };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                let _ = unsafe { CloseHandle(job) };
                return Err(format!("SetInformationJobObject failed (err {err})"));
            }
            *guard = Some(job as usize);
            job
        }
    };
    let ok = unsafe { AssignProcessToJobObject(job, raw_proc) };
    if ok == 0 {
        return Err(format!(
            "AssignProcessToJobObject failed (err {})",
            unsafe { GetLastError() }
        ));
    }
    Ok(())
}

#[cfg(windows)]
pub fn attach_child_to_kill_job(child: &tokio::process::Child) -> Result<(), String> {
    let raw_proc = child
        .raw_handle()
        .ok_or_else(|| "Child process handle unavailable for Job Object".to_string())?;
    attach_raw_handle_to_kill_job(raw_proc)
}

#[cfg(windows)]
pub fn attach_std_child_to_kill_job(child: &std::process::Child) -> Result<(), String> {
    use std::os::windows::io::AsRawHandle;
    attach_raw_handle_to_kill_job(child.as_raw_handle())
}

#[cfg(not(windows))]
pub fn attach_child_to_kill_job(_child: &tokio::process::Child) -> Result<(), String> {
    Err("Kill-on-close job attach is only supported on Windows".into())
}

#[cfg(not(windows))]
pub fn attach_std_child_to_kill_job(_child: &std::process::Child) -> Result<(), String> {
    Err("Kill-on-close job attach is only supported on Windows".into())
}
