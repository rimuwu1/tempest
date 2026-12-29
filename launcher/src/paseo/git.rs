//! The Git Changes pane (`paseo-ref` `panels/changes/`, `git/`): shells out to
//! `git` (`status --porcelain`, `diff`, `diff --staged`, `log -n 15
//! --oneline`) — the same approach as Paseo's `git-metadata/run-git-command`,
//! no libgit2. File list with A/M/D badges plus a colored unified diff viewer.

use std::path::PathBuf;
use std::process::Command;

use iced::widget::{button, column, container, row, scrollable, text, Space};
use iced::{Color, Element, Font, Length, Task};

use crate::theme;
use crate::{paseo::PaseoMsg, Message};

fn msg(m: PaseoMsg) -> Message {
    Message::Paseo(m)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    Added,
    Modified,
    Deleted,
    Renamed,
    Untracked,
}

impl Change {
    fn badge(self) -> (&'static str, Color) {
        match self {
            Change::Added => ("A", theme::OK),
            Change::Modified => ("M", theme::WARN),
            Change::Deleted => ("D", theme::ERR),
            Change::Renamed => ("R", theme::GLASS),
            Change::Untracked => ("?", theme::fg_3()),
        }
    }

    fn from_codes(x: char, y: char) -> Change {
        let c = if y != ' ' { y } else { x };
        match c {
            'A' => Change::Added,
            'D' => Change::Deleted,
            'R' => Change::Renamed,
            '?' => Change::Untracked,
            _ => Change::Modified,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FileChange {
    pub path: String,
    pub change: Change,
    pub staged: bool,
}

#[derive(Debug, Clone)]
pub struct Commit {
    pub hash: String,
    pub subject: String,
}

#[derive(Debug, Clone)]
pub struct State {
    pub files: Vec<FileChange>,
    pub commits: Vec<Commit>,
    pub selected: Option<usize>,
    pub diff: String,
    pub cwd: Option<PathBuf>,
    pub error: Option<String>,
    pub gen: u32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            files: Vec::new(),
            commits: Vec::new(),
            selected: None,
            diff: String::new(),
            cwd: None,
            error: None,
            gen: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GitMsg {
    Refresh,
    Select(usize),
    Loaded(Result<Loaded, String>),
}

#[derive(Debug, Clone)]
pub struct Loaded {
    pub files: Vec<FileChange>,
    pub commits: Vec<Commit>,
    pub diff: String,
}

fn git(cwd: &PathBuf, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn parse_status(raw: &str) -> Vec<FileChange> {
    raw.lines()
        .filter_map(|l| {
            if l.len() < 4 {
                return None;
            }
            let x = l.as_bytes()[0] as char;
            let y = l.as_bytes()[1] as char;
            let path = l[3..].trim().trim_matches('"').to_string();
            Some(FileChange {
                path,
                change: Change::from_codes(x, y),
                staged: x != ' ' && x != '?',
            })
        })
        .collect()
}

fn parse_log(raw: &str) -> Vec<Commit> {
    raw.lines()
        .filter_map(|l| {
            let mut parts = l.splitn(2, ' ');
            let hash = parts.next()?.to_string();
            Some(Commit {
                hash,
                subject: parts.next().unwrap_or("").to_string(),
            })
        })
        .collect()
}

/// Refresh: porcelain status + log, then the diff of the selected file.
pub fn refresh(st: &mut State) -> Task<PaseoMsg> {
    let Some(cwd) = st.cwd.clone() else {
        return Task::none();
    };
    st.gen += 1;
    Task::perform(
        tokio::task::spawn_blocking(move || {
            let files = parse_status(&git(&cwd, &["status", "--porcelain"])?);
            let commits = parse_log(&git(&cwd, &["log", "-n", "15", "--oneline"])?);
            let diff = if files.is_empty() {
                String::new()
            } else {
                let p = files[0].path.clone();
                let staged = files[0].staged;
                let staged_args = ["diff", "--staged", "--", p.as_str()];
                let unstaged_args = ["diff", "--", p.as_str()];
                git(&cwd, if staged { &staged_args[..] } else { &unstaged_args[..] })
                    .unwrap_or_default()
            };
            Ok::<Loaded, String>(Loaded {
                files,
                commits,
                diff,
            })
        }),
        |r| GitMsg::Loaded(r.unwrap_or_else(|e| Err(e.to_string()))),
    )
    .map(PaseoMsg::Git)
}

fn diff_line(line: &str) -> Color {
    if line.starts_with('+') && !line.starts_with("+++") {
        theme::OK
    } else if line.starts_with('-') && !line.starts_with("---") {
        theme::ERR
    } else if line.starts_with("@@") {
        theme::accent()
    } else if line.starts_with("diff ") || line.starts_with("index ") {
        theme::fg_3()
    } else {
        theme::fg_2()
    }
}

pub fn view(st: &State) -> Element<'_, Message> {
    let mut list = column![].spacing(1);
    for (i, f) in st.files.iter().enumerate() {
        let (badge, color) = f.change.badge();
        let active = st.selected == Some(i);
        list = list.push(
            button(
                row![
                    text(badge).size(11).color(color).font(Font::MONOSPACE),
                    text(f.path.clone()).size(12).color(if active { theme::fg() } else { theme::fg_2() }),
                    Space::with_width(Length::Fill),
                ]
                .spacing(6)
                .align_y(iced::alignment::Vertical::Center),
            )
            .on_press(msg(PaseoMsg::Git(GitMsg::Select(i))))
            .padding([3, 6])
            .width(Length::Fill)
            .style(theme::btn_subtab(active)),
        );
    }
    if st.files.is_empty() {
        list = list.push(text("Working tree clean").size(12).color(theme::fg_3()));
    }

    let mut commits = column![].spacing(1);
    for c in &st.commits {
        commits = commits.push(
            row![
                text(c.hash.clone()).size(11).color(theme::fg_3()).font(Font::MONOSPACE),
                text(c.subject.clone()).size(11).color(theme::fg_2()),
            ]
            .spacing(6),
        );
    }

    let mut diff_view = column![].spacing(0);
    for line in st.diff.lines() {
        diff_view = diff_view.push(
            text(line.to_string())
                .size(12)
                .color(diff_line(line))
                .font(Font::MONOSPACE)
                .width(Length::Fill),
        );
    }
    if st.diff.is_empty() {
        diff_view = diff_view.push(text("No diff").size(12).color(theme::fg_3()));
    }

    let mut head = row![
        button(text("Refresh").size(11).color(theme::fg_2()))
            .on_press(msg(PaseoMsg::Git(GitMsg::Refresh)))
            .padding([3, 8])
            .style(theme::btn_quiet),
        Space::with_width(Length::Fill),
    ]
    .spacing(6);
    if let Some(e) = &st.error {
        head = head.push(text(e.clone()).size(11).color(theme::ERR));
    }

    container(
        column![
            head,
            row![
                container(scrollable(list).height(Length::Fill))
                    .width(260)
                    .padding([0, 6])
                    .style(theme::pane_style),
                container(scrollable(commits).height(Length::Fill))
                    .width(220)
                    .padding([0, 6])
                    .style(theme::pane_style),
                container(scrollable(diff_view).height(Length::Fill))
                    .padding([0, 8])
                    .style(theme::log_pane_style),
            ]
            .spacing(0),
        ]
        .spacing(6),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}