//! Pure-Rust zero-dependency Windows system tray icon (`Shell_NotifyIconW`)
//! plus Rimuru slime RGBA window icon generator.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayCommand {
    Show,
    Unload,
    Quit,
}

#[derive(Clone)]
pub struct TrayHandle {
    queue: Arc<Mutex<VecDeque<TrayCommand>>>,
}

impl TrayHandle {
    pub fn start(proxy_port: u16) -> Self {
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        #[cfg(windows)]
        {
            let q = queue.clone();
            std::thread::Builder::new()
                .name("tempest-tray".into())
                .spawn(move || win32::run_tray_thread(q, proxy_port))
                .ok();
        }
        #[cfg(not(windows))]
        let _ = proxy_port;
        Self { queue }
    }

    pub fn drain_commands(&self) -> Vec<TrayCommand> {
        let mut g = self.queue.lock().unwrap();
        g.drain(..).collect()
    }
}

/// Renders the Tempest Rimuru slime hex mark into RGBA8 pixels for `iced::window::icon`.
pub fn render_slime_icon_rgba(size: u32) -> Vec<u8> {
    let mut out = vec![0u8; (size * size * 4) as usize];
    let s = size as f32;
    let cx = s * 0.5;
    let cy = s * 0.5;
    let r = s * 0.44;
    let u = s / 16.0;
    let bx = cx - 4.0 * u;
    let by = cy - 2.5 * u;

    let verts: [(f32, f32); 6] = std::array::from_fn(|k| {
        let ang = std::f32::consts::PI / 3.0 * k as f32 - std::f32::consts::PI / 2.0;
        (cx + r * ang.cos(), cy + r * ang.sin())
    });

    let inside_hex = |x: f32, y: f32| {
        let mut inside = false;
        let mut j = 5;
        for i in 0..6 {
            let (xi, yi) = verts[i];
            let (xj, yj) = verts[j];
            if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-6) + xi) {
                inside = !inside;
            }
            j = i;
        }
        inside
    };

    let dist_edge = |x: f32, y: f32| {
        let mut best = f32::MAX;
        for i in 0..6 {
            let (x1, y1) = verts[i];
            let (x2, y2) = verts[(i + 1) % 6];
            let dx = x2 - x1;
            let dy = y2 - y1;
            let t = (((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0.0, 1.0);
            let d = ((x - (x1 + t * dx)).powi(2) + (y - (y1 + t * dy)).powi(2)).sqrt();
            if d < best {
                best = d;
            }
        }
        best
    };

    let stroke_w = (s * 0.045).max(0.9);
    for y in 0..size {
        let py = y as f32 + 0.5;
        for x in 0..size {
            let px = x as f32 + 0.5;
            let mut col = [0u8, 0, 0, 0];
            if inside_hex(px, py) {
                col = [12, 16, 23, 255];
            }
            if dist_edge(px, py) <= stroke_w * 0.65 {
                col = [56, 189, 248, 255];
            }
            if px >= bx + u && px < bx + 7.0 * u && py >= by && py < by + u {
                col = [125, 211, 252, 255];
            } else if px >= bx && px < bx + 8.0 * u && py >= by + u && py < by + 4.0 * u {
                col = [56, 189, 248, 255];
            } else if px >= bx + u && px < bx + 7.0 * u && py >= by + 4.0 * u && py < by + 5.0 * u {
                col = [2, 132, 199, 255];
            }
            if ((px >= bx + 2.0 * u && px < bx + 3.0 * u)
                || (px >= bx + 5.0 * u && px < bx + 6.0 * u))
                && py >= by + 2.0 * u
                && py < by + 3.0 * u
            {
                col = [8, 11, 16, 255];
            }
            let idx = ((y * size + x) * 4) as usize;
            out[idx..idx + 4].copy_from_slice(&col);
        }
    }
    out
}

#[cfg(windows)]
mod win32 {
    use super::TrayCommand;
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex, OnceLock};

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hicon = *mut c_void;
    type Hmenu = *mut c_void;
    type Wparam = usize;
    type Lparam = isize;
    type Lresult = isize;

    const WM_USER: u32 = 0x0400;
    const WM_TRAYICON: u32 = WM_USER + 42;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_LBUTTONDBLCLK: u32 = 0x0203;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_DESTROY: u32 = 0x0002;
    const NIM_ADD: u32 = 0;
    const NIM_DELETE: u32 = 2;
    const NIF_MESSAGE: u32 = 0x01;
    const NIF_ICON: u32 = 0x02;
    const NIF_TIP: u32 = 0x04;
    const MF_STRING: u32 = 0x0000;
    const MF_SEPARATOR: u32 = 0x0800;
    const TPM_RIGHTBUTTON: u32 = 0x0002;
    const TPM_RETURNCMD: u32 = 0x0100;
    const IDI_APPLICATION: usize = 32512;

    const CMD_OPEN: usize = 1001;
    const CMD_UNLOAD: usize = 1002;
    const CMD_QUIT: usize = 1003;

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        wparam: Wparam,
        lparam: Lparam,
        time: u32,
        pt: Point,
        lprivate: u32,
    }

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfn_wnd_proc: Option<unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        hinstance: Hinstance,
        hicon: Hicon,
        hcursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    struct NotifyIconDataW {
        cb_size: u32,
        hwnd: Hwnd,
        u_id: u32,
        u_flags: u32,
        u_callback_message: u32,
        hicon: Hicon,
        sz_tip: [u16; 128],
        dw_state: u32,
        dw_state_mask: u32,
        sz_info: [u16; 256],
        u_timeout_or_version: u32,
        sz_info_title: [u16; 64],
        dw_info_flags: u32,
        guid_item: [u8; 16],
        h_balloon_icon: Hicon,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(lp_wnd_class: *const WndClassW) -> u16;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: Hwnd,
            menu: Hmenu,
            instance: Hinstance,
            param: *mut c_void,
        ) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
        fn GetMessageW(lp_msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> Lresult;
        fn PostQuitMessage(exit_code: i32);
        fn LoadIconW(hinstance: Hinstance, icon_name: *const u16) -> Hicon;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(hmenu: Hmenu, flags: u32, id: usize, text: *const u16) -> i32;
        fn TrackPopupMenu(
            hmenu: Hmenu,
            flags: u32,
            x: i32,
            y: i32,
            reserved: i32,
            hwnd: Hwnd,
            rect: *const c_void,
        ) -> i32;
        fn DestroyMenu(hmenu: Hmenu) -> i32;
        fn GetCursorPos(pt: *mut Point) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *mut NotifyIconDataW) -> i32;
    }

    static TRAY_QUEUE: OnceLock<Arc<Mutex<VecDeque<TrayCommand>>>> = OnceLock::new();

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn push_cmd(cmd: TrayCommand) {
        if let Some(q) = TRAY_QUEUE.get() {
            if let Ok(mut g) = q.lock() {
                g.push_back(cmd);
            }
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        wparam: Wparam,
        lparam: Lparam,
    ) -> Lresult {
        match msg {
            WM_TRAYICON => {
                let ev = (lparam & 0xFFFF) as u32;
                if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                    push_cmd(TrayCommand::Show);
                } else if ev == WM_RBUTTONUP {
                    let menu = CreatePopupMenu();
                    let open_w = wide("Open Tempest");
                    let unload_w = wide("Unload Active Model");
                    let quit_w = wide("Quit Tempest");
                    AppendMenuW(menu, MF_STRING, CMD_OPEN, open_w.as_ptr());
                    AppendMenuW(menu, MF_STRING, CMD_UNLOAD, unload_w.as_ptr());
                    AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
                    AppendMenuW(menu, MF_STRING, CMD_QUIT, quit_w.as_ptr());

                    let mut pt = Point { x: 0, y: 0 };
                    GetCursorPos(&mut pt);
                    SetForegroundWindow(hwnd);
                    let picked = TrackPopupMenu(
                        menu,
                        TPM_RIGHTBUTTON | TPM_RETURNCMD,
                        pt.x,
                        pt.y,
                        0,
                        hwnd,
                        std::ptr::null(),
                    ) as usize;
                    DestroyMenu(menu);

                    match picked {
                        CMD_OPEN => push_cmd(TrayCommand::Show),
                        CMD_UNLOAD => push_cmd(TrayCommand::Unload),
                        CMD_QUIT => push_cmd(TrayCommand::Quit),
                        _ => {}
                    }
                }
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run_tray_thread(queue: Arc<Mutex<VecDeque<TrayCommand>>>, proxy_port: u16) {
        let _ = TRAY_QUEUE.set(queue);
        unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let class_name = wide("TempestTrayMsgWindow");
            let wc = WndClassW {
                style: 0,
                lpfn_wnd_proc: Some(wnd_proc),
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                hinstance: hinst,
                hicon: std::ptr::null_mut(),
                hcursor: std::ptr::null_mut(),
                hbr_background: std::ptr::null_mut(),
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
            };
            RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                class_name.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null_mut(),
            );
            if hwnd.is_null() {
                return;
            }

            // Load embedded Tauri icon resource ID 32512 (`icons/tempest.ico` via tauri-build).
            #[allow(clippy::manual_dangling_ptr)]
            let hicon = LoadIconW(hinst, IDI_APPLICATION as *const u16);
            if hicon.is_null() {
                eprintln!("Tempest tray: LoadIconW(hinst, 32512) returned null");
            }

            let mut nid: NotifyIconDataW = std::mem::zeroed();
            nid.cb_size = std::mem::size_of::<NotifyIconDataW>() as u32;
            nid.hwnd = hwnd;
            nid.u_id = 1;
            nid.u_flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.u_callback_message = WM_TRAYICON;
            nid.hicon = hicon;
            let tip = format!("Tempest (:{proxy_port})");
            for (dst, src) in nid.sz_tip.iter_mut().zip(tip.encode_utf16()) {
                *dst = src;
            }
            Shell_NotifyIconW(NIM_ADD, &mut nid);

            let mut msg: Msg = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            Shell_NotifyIconW(NIM_DELETE, &mut nid);
        }
    }
}
