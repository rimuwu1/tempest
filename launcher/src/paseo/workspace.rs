//! The Paseo workspace shell (`paseo-ref` `workspace-*`): a tab strip, a
//! collapsible file tree, and the Timeline / Changes / Terminal pane switcher.

use std::path::{Path, PathBuf};

use iced::widget::{button, column, container, row, scrollable, text, Space};
use iced::{Element, Length};

use crate::paseo::PaseoMsg;
use crate::theme;
use crate::Message;

fn msg(m: PaseoMsg) -> Message {
    Message::Paseo(m)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pane {
    Timeline,
    Changes,
    Terminal,
}

impl Default for Pane {
    fn default() -> Self {
        Pane::Timeline
    }
}

impl Pane {
    pub const ALL: [Pane; 3] = [Pane::Timeline, Pane::Changes, Pane::Terminal];
    pub fn label(self) -> &'static str {
        match self {
            Pane::Timeline => "Timeline",
            Pane::Changes => "Changes",
            Pane::Terminal => "Terminal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceMsg {
    SelectTab(usize),
    #[allow(dead_code)] // wired once tabs are closable from the strip
    CloseTab(usize),
    SetPane(Pane),
    ToggleTree,
    ToggleNode(usize),
    #[allow(dead_code)] // the sidebar drives root changes directly for now
    OpenRoot(PathBuf),
}

#[derive(Debug, Clone)]
pub struct Tab {
    pub label: String,
    #[allow(dead_code)] // surfaced once multi-root workspaces land
    pub path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub path: PathBuf,
    pub depth: usize,
    pub is_dir: bool,
    pub open: bool,
}

#[derive(Debug, Default)]
pub struct State {
    pub tabs: Vec<Tab>,
    pub active: usize,
    pub pane: Pane,
    pub tree: Vec<Node>,
    pub tree_open: bool,
    pub root: Option<PathBuf>,
}

const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules"];

/// Depth-first walk of `root`, skipping the noisy build/VCS directories.
pub fn walk(root: &Path) -> Vec<Node> {
    let mut out = Vec::new();
    let mut queue: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    while let Some((path, depth)) = queue.pop() {
        let Ok(rd) = std::fs::read_dir(&path) else {
            continue;
        };
        let mut kids: Vec<Node> = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let p = e.path();
                let name = e.file_name().to_string_lossy().to_string();
                let is_dir = p.is_dir();
                Some(Node {
                    name,
                    path: p,
                    depth,
                    is_dir,
                    open: false,
                })
            })
            .filter(|n| !(n.is_dir && SKIP_DIRS.contains(&n.name.as_str())))
            .collect();
        kids.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then(a.name.to_lowercase().cmp(&b.name.to_lowercase())));
        // Re-queue directories so their children appear at depth+1.
        let dirs: Vec<PathBuf> = kids.iter().filter(|k| k.is_dir).map(|k| k.path.clone()).collect();
        out.extend(kids);
        for d in dirs {
            queue.push((d, depth + 1));
        }
    }
    out
}

fn tab_btn<'a>(label: &'a str, active: bool, m: Message) -> Element<'a, Message> {
    button(
        text(label)
            .size(12)
            .color(if active { theme::fg() } else { theme::fg_3() }),
    )
    .on_press(m)
    .padding([5, 10])
    .style(move |_: &iced::Theme, status: button::Status| button::Style {
        background: Some(
            (if active {
                theme::SURFACE_ALT
            } else if matches!(status, button::Status::Hovered) {
                theme::LINE_SOFT
            } else {
                theme::BG
            })
                .into(),
        ),
        text_color: theme::fg(),
        border: iced::Border {
            color: if active { theme::accent() } else { theme::LINE_SOFT },
            width: if active { 1.0 } else { 0.0 },
            radius: 5.0.into(),
        },
        shadow: iced::Shadow::default(),
    })
    .into()
}

pub fn view(st: &State) -> Element<'_, Message> {
    // ---- tab strip ----
    let mut strip = row![].spacing(4);
    for (i, t) in st.tabs.iter().enumerate() {
        strip = strip.push(tab_btn(
            &t.label,
            st.active == i,
            msg(PaseoMsg::Workspace(WorkspaceMsg::SelectTab(i))),
        ));
    }
    strip = strip.push(Space::with_width(Length::Fill));

    // ---- split-pane switcher ----
    let mut panes = row![].spacing(4);
    for p in Pane::ALL {
        panes = panes.push(tab_btn(
            p.label(),
            st.pane == p,
            msg(PaseoMsg::Workspace(WorkspaceMsg::SetPane(p))),
        ));
    }

    let header = container(
        row![strip, Space::with_width(Length::Fill), panes]
            .spacing(6)
            .align_y(iced::alignment::Vertical::Center),
    )
    .width(Length::Fill)
    .padding([6, 0]);

    // ---- file tree ----
    let tree_btn = button(
        row![
            text(if st.tree_open { "▾" } else { "▸" }).size(12).color(theme::fg_3()),
            text("Files").size(12).color(theme::fg_2()),
        ]
        .spacing(6)
        .align_y(iced::alignment::Vertical::Center),
    )
    .on_press(msg(PaseoMsg::Workspace(WorkspaceMsg::ToggleTree)))
    .padding([4, 8])
    .style(theme::btn_quiet);

    let mut tree_col = column![tree_btn].spacing(2);
    if st.tree_open {
        let mut rows = column![].spacing(1);
        for (i, n) in st.tree.iter().enumerate() {
            let indent = 8 + n.depth * 10;
            let glyph = if n.is_dir {
                if n.open { "▾" } else { "▸" }
            } else {
                "·"
            };
            let row_el: Element<'_, Message> = row![
                Space::with_width(indent as u16),
                text(glyph).size(11).color(theme::fg_3()),
                text(n.name.clone())
                    .size(12)
                    .color(if n.is_dir { theme::fg_2() } else { theme::fg() }),
            ]
            .spacing(4)
            .align_y(iced::alignment::Vertical::Center)
            .into();
            let r = if n.is_dir {
                button(row_el)
                    .on_press(msg(PaseoMsg::Workspace(WorkspaceMsg::ToggleNode(i))))
                    .padding([2, 4])
                    .width(Length::Fill)
                    .style(theme::btn_quiet)
                    .into()
            } else {
                row_el
            };
            rows = rows.push(r);
        }
        tree_col = tree_col.push(container(scrollable(rows).height(Length::Fill)).padding([0, 4]));
    }

    if !st.tree_open {
        return container(header).width(Length::Fill).into();
    }

    container(
        row![
            container(tree_col)
                .width(180)
                .padding([6, 6])
                .style(theme::pane_card_style),
            container(header).width(Length::Fill),
        ]
        .spacing(8),
    )
    .width(Length::Fill)
    .into()
}