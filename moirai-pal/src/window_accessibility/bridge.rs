//! Translate one validated PAL snapshot and admit typed client actions.
use super::{
    AccessibilityAction, AccessibilityActionRequest, AccessibilityRole, AccessibilityTree,
    MAX_ACCESSIBILITY_TEXT_BYTES,
};
use accesskit::{
    Action, ActionData, ActionRequest, Node, NodeId, Role, TreeId, TreeInfo, TreeUpdate,
};

impl AccessibilityTree {
    /// Translate this complete validated snapshot for an active native adapter.
    #[must_use]
    pub fn to_accesskit(&self) -> TreeUpdate {
        let nodes = self
            .nodes
            .iter()
            .map(|source| {
                // Each adapter represents one window. AT-SPI provides the
                // application above it and only emits window activation for
                // the top-level window. Nested applications stay embedded.
                let role =
                    if source.id == self.root && source.role == AccessibilityRole::Application {
                        Role::Window
                    } else {
                        accesskit_role(source.role)
                    };
                let mut node = Node::new(role);
                if !source.name.is_empty() {
                    node.set_label(source.name.clone());
                }
                if let Some(description) = &source.description {
                    node.set_description(description.clone());
                }
                if let Some(value) = &source.value {
                    node.set_value(value.clone());
                } else if source.role == AccessibilityRole::Text && !source.name.is_empty() {
                    // AccessKit derives the platform name of a static label
                    // from its value. PAL text nodes can carry only a name.
                    node.set_value(source.name.clone());
                }
                if let Some(shortcut) = &source.keyboard_shortcut {
                    node.set_keyboard_shortcut(shortcut.clone());
                }
                if !source.children.is_empty() {
                    node.set_children(
                        source
                            .children
                            .iter()
                            .copied()
                            .map(NodeId::from)
                            .collect::<Vec<_>>(),
                    );
                }
                if source.hidden {
                    node.set_hidden();
                }
                if source.disabled {
                    node.set_disabled();
                }
                if source.focusable {
                    node.add_action(Action::Focus);
                }
                if let Some(expanded) = source.expanded {
                    node.set_expanded(expanded);
                }
                if let Some(selected) = source.selected {
                    node.set_selected(selected);
                }
                if let Some(checked) = source.checked {
                    node.set_toggled(checked.into());
                }
                for action in &source.actions {
                    node.add_action(accesskit_action(*action));
                    match action {
                        AccessibilityAction::SetValue => node.add_action(Action::SetValue),
                        AccessibilityAction::AdjustValue => node.add_action(Action::Decrement),
                        AccessibilityAction::Open => node.add_action(Action::Collapse),
                        _ => {}
                    }
                }
                (NodeId::from(source.id), node)
            })
            .collect();
        TreeUpdate {
            nodes,
            tree: Some(TreeInfo::new(NodeId::from(self.root))),
            tree_id: TreeId::ROOT,
            focus: NodeId::from(self.focus),
        }
    }
}

fn accesskit_role(role: AccessibilityRole) -> Role {
    match role {
        AccessibilityRole::Application => Role::Application,
        AccessibilityRole::Main => Role::Main,
        AccessibilityRole::Navigation => Role::Navigation,
        AccessibilityRole::Complementary => Role::Complementary,
        AccessibilityRole::TabList => Role::TabList,
        AccessibilityRole::Tab => Role::Tab,
        AccessibilityRole::Group => Role::Group,
        AccessibilityRole::Toolbar => Role::Toolbar,
        AccessibilityRole::Menu => Role::Menu,
        AccessibilityRole::MenuItem => Role::MenuItem,
        AccessibilityRole::Button => Role::Button,
        AccessibilityRole::Text => Role::Label,
        AccessibilityRole::TextInput => Role::TextInput,
        AccessibilityRole::CheckBox => Role::CheckBox,
        AccessibilityRole::Radio => Role::RadioButton,
        AccessibilityRole::Slider => Role::Slider,
        AccessibilityRole::ComboBox => Role::ComboBox,
        AccessibilityRole::Dialog => Role::Dialog,
        AccessibilityRole::Status => Role::Status,
        AccessibilityRole::Table => Role::Table,
    }
}

fn accesskit_action(action: AccessibilityAction) -> Action {
    match action {
        AccessibilityAction::Activate | AccessibilityAction::Toggle => Action::Click,
        AccessibilityAction::Focus => Action::Focus,
        AccessibilityAction::SetValue => Action::ReplaceSelectedText,
        AccessibilityAction::AdjustValue => Action::Increment,
        AccessibilityAction::Open => Action::Expand,
    }
}

impl AccessibilityActionRequest {
    /// Decode a native request for this single-tree host. Reject other trees,
    /// malformed payloads and oversized values before crossing a thread boundary.
    #[must_use]
    pub fn from_accesskit(request: ActionRequest) -> Option<Self> {
        if request.target_tree != TreeId::ROOT || request.target_node.0 == 0 {
            return None;
        }
        let (action, delta, value) = match (request.action, request.data) {
            (Action::Click, None) => (AccessibilityAction::Activate, None, None),
            (Action::Focus, None) => (AccessibilityAction::Focus, None, None),
            (Action::ReplaceSelectedText | Action::SetValue, Some(ActionData::Value(value)))
                if value.len() <= MAX_ACCESSIBILITY_TEXT_BYTES =>
            {
                (AccessibilityAction::SetValue, None, Some(value.into()))
            }
            (Action::Increment, None) => (AccessibilityAction::AdjustValue, Some(1), None),
            (Action::Decrement, None) => (AccessibilityAction::AdjustValue, Some(-1), None),
            (Action::Expand | Action::Collapse, None) => (AccessibilityAction::Open, None, None),
            _ => return None,
        };
        Some(Self {
            target_node: request.target_node.0,
            action,
            value,
            delta,
        })
    }
}
