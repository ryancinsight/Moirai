//! Value and native-host tests for the window provider.

mod capture_reentry;
mod destruction;
mod dispatch;
mod global_hotkey;
mod icons;
#[cfg(feature = "metrics")]
mod input_counts;
mod key_message_encoding;
mod menu_bar;
mod native_window_input;
mod native_window_lifecycle;
mod pointer_capture;
mod popup_menu;
mod present_region;
mod state_ownership;
mod tray_icon;
mod value_decoding;
mod wheel_and_modifiers;
mod window_placement;
