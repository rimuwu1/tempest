//! The Paseo harness (`paseo-ref/packages/app/src`): a native iced 0.13 port of
//! the Paseo workspace surfaces — sidebar, workspace shell, live agent
//! timeline, tool-call cards, composer, Git Changes and an embedded terminal.
//! Workspace state persists to the app data dir via `dirs`.

pub mod agents;
pub mod composer;
pub mod git;
pub mod sidebar;
pub mod terminal;
pub mod timeline;
pub mod tool_calls;
pub mod workspace;

use std::path::PathBuf;

use iced::widget::{column, container, row, text, Space};
use iced::{Element, Length, Task};

use crate::models_catalog::{self, InstalledModel};
use crate::theme;
use crate::Message;

fn resolve_model_id(selected: Option<&str>, models: &[InstalledModel]) -> Option<String> {
    selected
        .and_then(|label| models.iter().find(|m| m.display_name == label).map(|m| m.id.clone()))
        .or_else(|| selected.map(|s| s.to_string()))
        .or_else(|| models.first().map(|m| m.id.clone()))
}

#[derive(Debug, Clone)]
pub enum PaseoMsg {
    Sidebar(sidebar::Msg),
    Workspace(workspace::WorkspaceMsg),
    Agent(agents::AgentMsg),
    Timeline(timeline::TimelineMsg),
    Composer(composer::ComposerMsg),
    Git(git::GitMsg),
    Terminal(terminal::TermMsg),
}

pub struct PaseoState {
    pub sidebar: sidebar::State,
    pub workspace: workspace::State,
    pub agents: agents::Registry,
    pub composer: composer::State,
    pub git: git::State,
    pub terminal: terminal::State,
    pub models: Vec<InstalledModel>,
    pub file: PathBuf,
}

impl Default for PaseoState {
    fn default() -> Self {
        let mut st = Self {
            sidebar: sidebar::State::default(),
            workspace: workspace::State::default(),
            agents: agents::Registry::default(),
            composer: composer::State::default(),
            git: git::State::default(),
            terminal: terminal::State::default(),
            models: models_catalog::scan_installed_models(&models_catalog::default_model_dirs()),
            file: Self::store_file(),
        };
        st.load();
        st
    }
}

impl PaseoState {
    fn store_file() -> PathBuf {
        dirs::data_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tempest")
            .join("paseo.json")
    }

    fn load(&mut self) {
        let Ok(raw) = std::fs::read_to_string(&self.file) else {
            return;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return;
        };
        if let Some(ws) = v["workspaces"].as_array() {
            self.sidebar.workspaces = ws
                .iter()
                .filter_map(|w| {
                    Some(sidebar::Workspace {
                        name: w["name"].as_str()?.to_string(),
                        path: w["path"].as_str()?.to_string(),
                    })
                })
                .collect();
        }
        if let Some(i) = v["active"].as_u64() {
            self.sidebar.active = (i as usize).checked_sub(1);
        }
        if let Some(p) = v["pane"].as_str() {
            self.workspace.pane = match p {
                "Changes" => workspace::Pane::Changes,
                "Terminal" => workspace::Pane::Terminal,
                _ => workspace::Pane::Timeline,
            };
        }
        if let Some(i) = v["root"].as_u64() {
            if let Some(w) = self.sidebar.workspaces.get(i as usize) {
                self.open_root(PathBuf::from(&w.path));
            }
        }
    }

    pub fn persist(&self) {
        let body = serde_json::json!({
            "workspaces": self.sidebar.workspaces,
            "active": self.sidebar.active.map(|i| i as u64 + 1),
            "pane": format!("{:?}", self.workspace.pane),
            "root": self.sidebar.active.map(|i| i as u64 + 1),
        });
        if let Some(dir) = self.file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(&self.file, body.to_string());
    }

    fn open_root(&mut self, path: PathBuf) {
        self.workspace.root = Some(path.clone());
        self.workspace.tree = workspace::walk(&path);
        self.git.cwd = Some(path);
        self.git.files.clear();
        self.git.diff.clear();
    }
}

fn dispatch(st: &mut PaseoState, msg: PaseoMsg) -> Task<PaseoMsg> {
    match msg {
        PaseoMsg::Sidebar(m) => match m {
            sidebar::Msg::New => {
                st.sidebar.new_open = true;
                st.sidebar.new_path.clear();
                Task::none()
            }
            sidebar::Msg::SetPath(s) => {
                st.sidebar.new_path = s;
                Task::none()
            }
            sidebar::Msg::Cancel => {
                st.sidebar.new_open = false;
                Task::none()
            }
            sidebar::Msg::Create => {
                let path = st.sidebar.new_path.trim().to_string();
                if !path.is_empty() {
                    let name = PathBuf::from(&path)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| path.clone());
                    st.sidebar.workspaces.push(sidebar::Workspace { name, path });
                    st.sidebar.active = Some(st.sidebar.workspaces.len() - 1);
                    st.sidebar.new_open = false;
                    st.persist();
                    if let Some(i) = st.sidebar.active {
                        if let Some(w) = st.sidebar.workspaces.get(i) {
                            st.open_root(PathBuf::from(&w.path));
                        }
                    }
                }
                Task::none()
            }
            sidebar::Msg::Filter(s) => {
                st.sidebar.filter = s;
                Task::none()
            }
            sidebar::Msg::Select(i) => {
                st.sidebar.active = Some(i);
                if let Some(w) = st.sidebar.workspaces.get(i) {
                    st.open_root(PathBuf::from(&w.path));
                }
                st.persist();
                git::refresh(&mut st.git)
            }
        },
        PaseoMsg::Workspace(m) => match m {
            workspace::WorkspaceMsg::SetPane(p) => {
                st.workspace.pane = p;
                st.persist();
                Task::none()
            }
            workspace::WorkspaceMsg::SelectTab(i) => {
                st.workspace.active = i;
                Task::none()
            }
            workspace::WorkspaceMsg::CloseTab(i) => {
                if i < st.workspace.tabs.len() {
                    st.workspace.tabs.remove(i);
                    st.workspace.active =
                        st.workspace.active.min(st.workspace.tabs.len().saturating_sub(1));
                }
                Task::none()
            }
            workspace::WorkspaceMsg::ToggleTree => {
                st.workspace.tree_open = !st.workspace.tree_open;
                Task::none()
            }
            workspace::WorkspaceMsg::ToggleNode(i) => {
                if let Some(n) = st.workspace.tree.get_mut(i) {
                    n.open = !n.open;
                }
                Task::none()
            }
            workspace::WorkspaceMsg::OpenRoot(p) => {
                st.open_root(p);
                Task::none()
            }
        },
        PaseoMsg::Agent(m) => match m {
            agents::AgentMsg::Spawn(idx, prompt) => {
                st.composer.clear();
                let target = st.agents.agents.get(idx).is_some().then_some(idx).or(st.agents.active);
                let Some(target) = target else {
                    return Task::none();
                };
                let Some(a) = st.agents.agents.get_mut(target) else {
                    return Task::none();
                };
                a.timeline.rows.push(timeline::Row::User(prompt.clone()));
                st.composer.busy = true;
                let model_id = resolve_model_id(st.composer.model.as_deref(), &st.models);
                let effort = st.composer.effort.clone();
                agents::run(a, prompt, model_id, effort).map(PaseoMsg::Agent)
            }
            agents::AgentMsg::Stop => {
                if let Some(a) = st.agents.active_mut() {
                    agents::stop(a);
                    st.composer.busy = false;
                }
                Task::none()
            }
            agents::AgentMsg::Event(ev) => {
                let mut scroll = false;
                if let Some(a) = st.agents.active_mut() {
                    scroll = a.timeline.apply(ev);
                }
                timeline::scroll_task::<PaseoMsg>(scroll)
            }
            agents::AgentMsg::Exited(code) => {
                if let Some(a) = st.agents.active_mut() {
                    a.status = if code == 0 {
                        agents::Status::Idle
                    } else {
                        agents::Status::Error
                    };
                    if code != 0 {
                        a.error = Some(format!("exited with {code}"));
                    }
                }
                st.composer.busy = false;
                Task::none()
            }
            agents::AgentMsg::Select(i) => {
                st.agents.active = Some(i);
                Task::none()
            }
        },
        PaseoMsg::Timeline(m) => {
            let Some(a) = st.agents.active_mut() else {
                return Task::none();
            };
            match m {
                timeline::TimelineMsg::ToggleThink(i) => {
                    if let Some(timeline::Row::Assistant { think_open, .. }) =
                        a.timeline.rows.get_mut(i)
                    {
                        *think_open = !*think_open;
                    }
                }
                timeline::TimelineMsg::ToggleTool(i) => {
                    if let Some(timeline::Row::Tool(c)) = a.timeline.rows.get_mut(i) {
                        c.open = !c.open;
                    }
                }
                timeline::TimelineMsg::SetFind(s) => a.timeline.find = s,
                timeline::TimelineMsg::ToggleFind => a.timeline.find_open = !a.timeline.find_open,
            }
            Task::none()
        }
        PaseoMsg::Composer(m) => match m {
            composer::ComposerMsg::Edit(a) => {
                st.composer.content.perform(a);
                Task::none()
            }
            composer::ComposerMsg::Model(s) => {
                st.composer.model = Some(s);
                Task::none()
            }
            composer::ComposerMsg::Effort(s) => {
                st.composer.effort = s;
                Task::none()
            }
            composer::ComposerMsg::Send => {
                let prompt = st.composer.prompt();
                if prompt.is_empty() {
                    return Task::none();
                }
                if st.agents.active().is_none() {
                    let cwd = st
                        .workspace
                        .root
                        .clone()
                        .unwrap_or_else(|| PathBuf::from("."));
                    st.agents.add("Agent 1".into(), "pi".into(), cwd);
                    st.agents.active = Some(0);
                }
                dispatch(st, PaseoMsg::Agent(agents::AgentMsg::Spawn(0, prompt)))
            }
            composer::ComposerMsg::Stop => dispatch(st, PaseoMsg::Agent(agents::AgentMsg::Stop)),
        },
        PaseoMsg::Git(m) => match m {
            git::GitMsg::Refresh => git::refresh(&mut st.git),
            git::GitMsg::Select(i) => {
                st.git.selected = Some(i);
                Task::none()
            }
            git::GitMsg::Loaded(r) => match r {
                Ok(l) => {
                    st.git.files = l.files;
                    st.git.commits = l.commits;
                    st.git.diff = l.diff;
                    st.git.error = None;
                    Task::none()
                }
                Err(e) => {
                    st.git.error = Some(e);
                    Task::none()
                }
            },
        },
        PaseoMsg::Terminal(m) => terminal::update(&mut st.terminal, m),
    }
}

pub fn update(st: &mut PaseoState, msg: PaseoMsg) -> Task<Message> {
    dispatch(st, msg).map(Message::Paseo)
}

pub fn view(st: &PaseoState) -> Element<'_, Message> {
    let body: Element<'_, Message> = match st.workspace.pane {
        workspace::Pane::Timeline => match st.agents.active() {
            Some(a) => timeline::view(&a.timeline),
            None => container(
                column![
                    Space::with_height(Length::FillPortion(2)),
                    text("No agent selected — type in the composer to start one.")
                        .size(13)
                        .color(theme::fg_3()),
                    Space::with_height(Length::FillPortion(3)),
                ]
                .spacing(0),
            )
            .width(Length::Fill)
            .height(Length::Fill)
            .into(),
        },
        workspace::Pane::Changes => git::view(&st.git),
        workspace::Pane::Terminal => terminal::view(&st.terminal),
    };

    row![
        sidebar::view(&st.sidebar, &st.agents),
        container(Space::with_width(1.0).height(Length::Fill)).style(|_| container::Style {
            background: Some(theme::LINE_SOFT.into()),
            ..Default::default()
        }),
        container(
            column![
                workspace::view(&st.workspace),
                container(body)
                    .width(Length::Fill)
                    .height(Length::FillPortion(1)),
                composer::view(&st.composer, &st.models),
            ]
            .spacing(6),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .padding([0, 10]),
    ]
    .spacing(0)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_displayed_first_model_when_none_selected() {
        let models = vec![InstalledModel {
            id: "muse-glimmer-1.5-30b".into(),
            display_name: "Muse-Glimmer 1.5 30B (Base STQ-3.00)".into(),
            file_name: "g.basalt".into(),
            path: "g.basalt".into(),
            size_gib: 13.0,
            config_path: None,
            port: 11436,
            default_spec: 16,
        }];
        assert_eq!(
            resolve_model_id(None, &models).as_deref(),
            Some("muse-glimmer-1.5-30b")
        );
        assert_eq!(
            resolve_model_id(Some("Muse-Glimmer 1.5 30B (Base STQ-3.00)"), &models).as_deref(),
            Some("muse-glimmer-1.5-30b")
        );
    }
}