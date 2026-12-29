//! The embedded terminal (`paseo-ref` `terminal/`, ghostty-vt as behaviour
//! reference only): ConPTY via `portable-pty` on Windows / forkpty on Unix,
//! decoded by `vtparse` into a pure-Rust screen buffer of scrolling text lines
//! with ANSI basic colours. Command input, Enter, Ctrl+C, resize and shell
//! restart are wired from the pane controls.

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use iced::futures::{SinkExt, StreamExt};
use iced::widget::{button, column, container, row, scrollable, text, text_input, Space};
use iced::{Color, Element, Font, Length, Task};
use portable_pty::{
    native_pty_system, ChildKiller, CommandBuilder, MasterPty, PtySize,
};
use vtparse::{CsiParam, VTActor, VTParser};

use crate::theme;
use crate::{paseo::PaseoMsg, Message};

fn msg(m: PaseoMsg) -> Message {
    Message::Paseo(m)
}

const ROWS: u16 = 24;
const COLS: u16 = 80;

/// The ANSI basic 16, indexed 0..=15.
const ANSI: [Color; 16] = [
    Color::from_rgb(0.0 / 255.0, 0.0 / 255.0, 0.0 / 255.0),
    Color::from_rgb(205.0 / 255.0, 49.0 / 255.0, 49.0 / 255.0),
    Color::from_rgb(13.0 / 255.0, 188.0 / 255.0, 121.0 / 255.0),
    Color::from_rgb(229.0 / 255.0, 229.0 / 255.0, 16.0 / 255.0),
    Color::from_rgb(36.0 / 255.0, 114.0 / 255.0, 200.0 / 255.0),
    Color::from_rgb(188.0 / 255.0, 63.0 / 255.0, 188.0 / 255.0),
    Color::from_rgb(17.0 / 255.0, 168.0 / 255.0, 205.0 / 255.0),
    Color::from_rgb(229.0 / 255.0, 229.0 / 255.0, 229.0 / 255.0),
    Color::from_rgb(102.0 / 255.0, 102.0 / 255.0, 102.0 / 255.0),
    Color::from_rgb(241.0 / 255.0, 76.0 / 255.0, 76.0 / 255.0),
    Color::from_rgb(35.0 / 255.0, 209.0 / 255.0, 139.0 / 255.0),
    Color::from_rgb(245.0 / 255.0, 233.0 / 255.0, 66.0 / 255.0),
    Color::from_rgb(58.0 / 255.0, 142.0 / 255.0, 140.0 / 255.0),
    Color::from_rgb(140.0 / 255.0, 71.0 / 255.0, 140.0 / 255.0),
    Color::from_rgb(13.0 / 255.0, 105.0 / 255.0, 105.0 / 255.0),
    Color::from_rgb(229.0 / 255.0, 229.0 / 255.0, 229.0 / 255.0),
];

#[derive(Debug, Clone, Copy)]
pub struct Cell {
    ch: char,
    fg: Color,
    bg: Color,
}

/// A fixed-size scrolling text screen.
#[derive(Debug, Clone)]
pub struct Screen {
    pub rows: Vec<Vec<Cell>>,
    pub cols: usize,
    pub cx: usize,
    pub cy: usize,
    fg: Color,
    bg: Color,
}

impl Screen {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows: vec![vec![
                Cell {
                    ch: ' ',
                    fg: theme::fg(),
                    bg: theme::LOG_BG,
                };
                cols
            ]; rows],
            cols,
            cx: 0,
            cy: 0,
            fg: theme::fg(),
            bg: theme::LOG_BG,
        }
    }

    fn blank(&self) -> Vec<Cell> {
        vec![
            Cell {
                ch: ' ',
                fg: theme::fg(),
                bg: theme::LOG_BG,
            };
            self.cols
        ]
    }

    fn put(&mut self, ch: char) {
        if self.cx >= self.cols {
            self.cx = 0;
            self.lf();
        }
        if let Some(row) = self.rows.get_mut(self.cy) {
            if self.cx < row.len() {
                row[self.cx] = Cell {
                    ch,
                    fg: self.fg,
                    bg: self.bg,
                };
            }
        }
        self.cx += 1;
    }

    fn lf(&mut self) {
        if self.cy + 1 < self.rows.len() {
            self.cy += 1;
        } else {
            self.rows.remove(0);
            self.rows.push(self.blank());
        }
    }

    fn erase_line(&mut self, from: usize, to: usize) {
        if let Some(row) = self.rows.get_mut(self.cy) {
            let len = row.len();
            for c in row.iter_mut().take(len).skip(from).take(to.saturating_sub(from)) {
                *c = Cell {
                    ch: ' ',
                    fg: theme::fg(),
                    bg: theme::LOG_BG,
                };
            }
        }
    }
}

/// Drive [`Screen`] from the parsed VT stream.
struct Actor<'a> {
    s: &'a mut Screen,
}

impl VTActor for Actor<'_> {
    fn print(&mut self, b: char) {
        self.s.put(b);
    }

    fn execute_c0_or_c1(&mut self, control: u8) {
        match control {
            b'\n' | 0x0b | 0x0c => self.s.lf(),
            b'\r' => self.s.cx = 0,
            0x08 => self.s.cx = self.s.cx.saturating_sub(1),
            b'\t' => self.s.cx = ((self.s.cx / 8) + 1) * 8,
            _ => {}
        }
    }

    fn csi_dispatch(
        &mut self,
        params: &[CsiParam],
        _intermediates: &[u8],
        _ignored: bool,
        byte: u8,
    ) {
        let n = |i: usize| params.get(i).and_then(|p| p.as_integer()).unwrap_or(0) as usize;
        match byte {
            b'm' => {
                for p in params {
                    let v = p.as_integer().unwrap_or(0);
                    match v {
                        0 => {
                            self.s.fg = theme::fg();
                            self.s.bg = theme::LOG_BG;
                        }
                        1 => {}
                        30..=37 => self.s.fg = ANSI[(v - 30) as usize],
                        39 => self.s.fg = theme::fg(),
                        40..=47 => self.s.bg = ANSI[(v - 40) as usize],
                        49 => self.s.bg = theme::LOG_BG,
                        90..=97 => self.s.fg = ANSI[(v - 90 + 8) as usize],
                        100..=107 => self.s.bg = ANSI[(v - 100 + 8) as usize],
                        _ => {}
                    }
                }
            }
            b'H' | b'f' => {
                self.s.cy = n(0).saturating_sub(1).min(self.s.rows.len().saturating_sub(1));
                self.s.cx = n(1).saturating_sub(1).min(self.s.cols.saturating_sub(1));
            }
            b'A' => self.s.cy = self.s.cy.saturating_sub(n(0).max(1)),
            b'B' => self.s.cy = (self.s.cy + n(0).max(1)).min(self.s.rows.len() - 1),
            b'C' => self.s.cx = (self.s.cx + n(0).max(1)).min(self.s.cols - 1),
            b'D' => self.s.cx = self.s.cx.saturating_sub(n(0).max(1)),
            b'J' => {
                self.s.rows = vec![self.s.blank(); self.s.rows.len()];
                self.s.cy = 0;
                self.s.cx = 0;
            }
            b'K' => self.s.erase_line(self.s.cx, self.s.cols),
            _ => {}
        }
    }

    fn dcs_hook(&mut self, _m: u8, _p: &[i64], _i: &[u8], _e: bool) {}
    fn dcs_put(&mut self, _b: u8) {}
    fn dcs_unhook(&mut self) {}
    fn esc_dispatch(&mut self, _p: &[i64], _i: &[u8], _e: bool, _b: u8) {}
    fn osc_dispatch(&mut self, _p: &[&[u8]]) {}
}

pub struct State {
    pub screen: Screen,
    pub input: String,
    pub running: bool,
    pub error: Option<String>,
    parser: VTParser,
    writer: Option<Arc<Mutex<Box<dyn Write + Send>>>>,
    master: Option<Arc<Mutex<Box<dyn MasterPty + Send>>>>,
    killer: Option<Arc<Mutex<Option<Box<dyn ChildKiller + Send + Sync>>>>>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            screen: Screen::new(ROWS as usize, COLS as usize),
            input: String::new(),
            running: false,
            error: None,
            parser: VTParser::new(),
            writer: None,
            master: None,
            killer: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum TermMsg {
    Start,
    Stop,
    Restart,
    Input(String),
    Submit,
    Interrupt,
    Resize(u16, u16),
    Output(Vec<u8>),
}

/// Open a ConPTY/forkpty, spawn the default shell and stream its output.
pub fn start(st: &mut State) -> Task<PaseoMsg> {
    st.stop_inner();
    let size = PtySize {
        rows: ROWS,
        cols: COLS,
        pixel_width: 0,
        pixel_height: 0,
    };
    let pair = match native_pty_system().openpty(size) {
        Ok(p) => p,
        Err(e) => {
            st.error = Some(e.to_string());
            return Task::none();
        }
    };
    let mut cmd = CommandBuilder::new_default_prog();
    cmd.cwd(std::env::current_dir().unwrap_or_default());
    let child = match pair.slave.spawn_command(cmd) {
        Ok(c) => c,
        Err(e) => {
            st.error = Some(e.to_string());
            return Task::none();
        }
    };
    drop(pair.slave);

    let reader = pair.master.try_clone_reader();
    let writer = pair.master.take_writer();
    st.master = Some(Arc::new(Mutex::new(pair.master)));
    st.writer = writer.ok().map(|w| Arc::new(Mutex::new(w)));
    st.killer = Some(Arc::new(Mutex::new(Some(child.clone_killer()))));
    st.running = true;
    st.error = None;

    let Ok(reader) = reader else {
        st.error = Some("pty reader unavailable".into());
        st.running = false;
        return Task::none();
    };
    let reader = Arc::new(Mutex::new(Some(reader)));

    let resize = update(st, TermMsg::Resize(30, 100));
    let stream = Task::stream(iced::stream::channel(64, move |mut tx| async move {
        loop {
            let r = reader.clone();
            let chunk = tokio::task::spawn_blocking(move || {
                let mut g = r.lock().unwrap();
                let Some(rd) = g.as_mut() else { return Vec::new() };
                let mut buf = [0u8; 4096];
                match rd.read(&mut buf) {
                    Ok(0) => Vec::new(),
                    Ok(n) => buf[..n].to_vec(),
                    Err(_) => Vec::new(),
                }
            })
            .await
            .unwrap_or_default();
            if chunk.is_empty() {
                break;
            }
            if tx.send(TermMsg::Output(chunk)).await.is_err() {
                break;
            }
        }
    })
    .map(PaseoMsg::Terminal));
    Task::batch(vec![resize, stream])
}

impl State {
    fn stop_inner(&mut self) {
        if let Some(k) = &self.killer {
            if let Some(mut killer) = k.lock().unwrap().take() {
                let _ = killer.kill();
            }
        }
        self.writer = None;
        self.master = None;
        self.killer = None;
        self.running = false;
    }

    fn write(&mut self, bytes: &[u8]) {
        if let Some(w) = &self.writer {
            if let Ok(mut g) = w.lock() {
                let _ = g.write_all(bytes);
                let _ = g.flush();
            }
        }
    }
}

pub fn update(st: &mut State, msg: TermMsg) -> Task<PaseoMsg> {
    match msg {
        TermMsg::Start | TermMsg::Restart => {
            st.screen = Screen::new(ROWS as usize, COLS as usize);
            start(st)
        }
        TermMsg::Stop => {
            st.stop_inner();
            Task::none()
        }
        TermMsg::Input(s) => {
            st.input = s;
            Task::none()
        }
        TermMsg::Submit => {
            let line = std::mem::take(&mut st.input);
            if !line.is_empty() {
                st.write(line.as_bytes());
                st.write(b"\r\n");
            }
            Task::none()
        }
        TermMsg::Interrupt => {
            st.write(b"\x03");
            Task::none()
        }
        TermMsg::Resize(rows, cols) => {
            if let Some(m) = &st.master {
                if let Ok(g) = m.lock() {
                    let _ = g.resize(PtySize {
                        rows: rows.max(1),
                        cols: cols.max(1),
                        pixel_width: 0,
                        pixel_height: 0,
                    });
                }
            }
            Task::none()
        }
        TermMsg::Output(bytes) => {
            let mut actor = Actor { s: &mut st.screen };
            st.parser.parse(&bytes, &mut actor);
            Task::none()
        }
    }
}

fn line_view(cells: &[Cell]) -> Element<'static, Message> {
    use iced::widget::rich_text;
    let mut spans = Vec::new();
    let mut run = String::new();
    let mut cur = cells.first().map(|c| (c.fg, c.bg));
    for c in cells {
        let key = (c.fg, c.bg);
        if Some(key) != cur {
            if !run.is_empty() {
                let (fg, bg) = cur.unwrap();
                spans.push(
                    iced::widget::span(std::mem::take(&mut run))
                        .color(fg)
                        .background(bg),
                );
            }
            cur = Some(key);
        }
        run.push(c.ch);
    }
    if !run.is_empty() {
        let (fg, bg) = cur.unwrap();
        spans.push(
            iced::widget::span(run).color(fg).background(bg),
        );
    }
    if spans.is_empty() {
        spans.push(iced::widget::span(" ").color(theme::fg()));
    }
    rich_text::<Message, _, _>(spans)
        .size(12)
        .font(Font::MONOSPACE)
        .width(Length::Fill)
        .into()
}

pub fn view(st: &State) -> Element<'_, Message> {
    let mut body = column![].spacing(0);
    for row in &st.screen.rows {
        body = body.push(line_view(row));
    }

    let controls = row![
        button(text("Ctrl+C").size(11).color(theme::GARNET))
            .on_press(msg(PaseoMsg::Terminal(TermMsg::Interrupt)))
            .padding([3, 8])
            .style(theme::btn_danger),
        button(text("Restart").size(11).color(theme::fg_2()))
            .on_press(msg(PaseoMsg::Terminal(TermMsg::Restart)))
            .padding([3, 8])
            .style(theme::btn_quiet),
        button(text(if st.running { "Stop" } else { "Start" }).size(11).color(theme::fg_2()))
            .on_press(msg(PaseoMsg::Terminal(if st.running {
                TermMsg::Stop
            } else {
                TermMsg::Start
            })))
            .padding([3, 8])
            .style(theme::btn_quiet),
        Space::with_width(Length::Fill),
    ]
    .spacing(6);

    container(
        column![
            controls,
            container(scrollable(body).height(Length::Fill))
                .padding([6, 8])
                .style(theme::log_pane_style),
            row![
                text_input("command…", &st.input)
                    .on_input(|s| msg(PaseoMsg::Terminal(TermMsg::Input(s))))
                    .on_submit(msg(PaseoMsg::Terminal(TermMsg::Submit)))
                    .size(12)
                    .font(Font::MONOSPACE)
                    .padding([4, 6]),
            ]
            .spacing(6),
        ]
        .spacing(6),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}