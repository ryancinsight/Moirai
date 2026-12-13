#![cfg(any(
    windows,
    all(
        feature = "desktop-accessibility",
        any(target_os = "macos", target_os = "linux")
    )
))]
//! Exercise the public adapter contract without a platform-specific window.
use accesskit::{Action, ActionData, ActionRequest, NodeId, Role, TreeId};
use moirai_pal::window_accessibility::{
    AccessibilityAction, AccessibilityActionRequest, AccessibilityNode, AccessibilityRole,
    AccessibilityTree, MAX_ACCESSIBILITY_TEXT_BYTES,
};
use tracing::info_span;

#[test]
fn native_bridge_preserves_field_identity_and_bounds_action_payloads() {
    let _subscriber = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let tree = info_span!("arrange").in_scope(|| {
        let mut root = AccessibilityNode::new(1, AccessibilityRole::Application, "Settings")
            .expect("valid root");
        root.set_children(vec![7, 8, 9, 10])
            .expect("valid child identity");
        let mut field =
            AccessibilityNode::new(7, AccessibilityRole::TextInput, "Name").expect("valid field");
        field
            .set_value(Some("東京".into()))
            .expect("valid initial value");
        field.set_focusable(true);
        field.add_action(AccessibilityAction::SetValue);
        let rate = AccessibilityNode::new(8, AccessibilityRole::Text, "Rate: 0.360 mL/hr")
            .expect("static result");
        let mut status = AccessibilityNode::new(9, AccessibilityRole::Text, "Status")
            .expect("explicitly named result");
        status.set_value(Some("完了".into())).expect("valid result");
        let mut list =
            AccessibilityNode::new(10, AccessibilityRole::TabList, "Pages").expect("tabs");
        list.set_children(vec![11]).expect("page selectors");
        let mut tab = AccessibilityNode::new(11, AccessibilityRole::Tab, "Details").expect("tab");
        tab.set_selected(Some(true));
        AccessibilityTree::from_nodes(1, 7, vec![root, field, rate, status, list, tab])
            .expect("valid connected tree")
    });
    let request = |text: &str| ActionRequest {
        target_tree: TreeId::ROOT,
        target_node: NodeId(7),
        action: Action::SetValue,
        data: Some(ActionData::Value(text.into())),
    };
    let text = "é".repeat(MAX_ACCESSIBILITY_TEXT_BYTES / 2);
    let (update, value) = info_span!("act").in_scope(|| {
        (
            tree.to_accesskit(),
            AccessibilityActionRequest::from_accesskit(request(&text))
                .expect("valid boundary value"),
        )
    });
    let _check = info_span!("assert").entered();
    assert_eq!(update.focus, NodeId(7));
    assert_eq!(update.nodes[0].1.role(), Role::Window);
    assert_eq!(update.nodes[2].1.role(), Role::Label);
    assert_eq!(update.nodes[2].1.value(), Some("Rate: 0.360 mL/hr"));
    assert_eq!(update.nodes[3].1.value(), Some("完了"));
    assert_eq!(update.nodes[3].1.label(), Some("Status"));
    assert_eq!(update.nodes[4].1.role(), Role::TabList);
    assert_eq!(update.nodes[5].1.role(), Role::Tab);
    assert_eq!(update.nodes[5].1.is_selected(), Some(true));
    let (id, field) = &update.nodes[1];
    assert_eq!(id, &update.focus);
    assert_eq!(field.role(), Role::TextInput);
    assert_eq!(field.label(), Some("Name"));
    assert_eq!(field.value(), Some("東京"));
    assert!(field.supports_action(Action::Focus));
    assert!(field.supports_action(Action::SetValue));
    assert_eq!(value.action, AccessibilityAction::SetValue);
    assert_eq!(value.target_node, 7);
    assert_eq!(value.value.as_deref(), Some(text.as_str()));
    for invalid in [
        request(&(text + "x")),
        ActionRequest {
            data: None,
            ..request("a")
        },
        ActionRequest {
            action: Action::Click,
            ..request("b")
        },
        ActionRequest {
            target_node: NodeId(0),
            ..request("c")
        },
    ] {
        assert!(AccessibilityActionRequest::from_accesskit(invalid).is_none());
    }
}
