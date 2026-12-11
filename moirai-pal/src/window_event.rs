//! Portable native input and lifecycle values.
//!
//! Virtual keys and wheel deltas retain the existing Windows-compatible
//! normalized representation; a host adapter is responsible for translation.

use crate::window_accessibility::AccessibilityActionRequest;

pub(crate) const CONTROL_BITS: u8 = 0b0000_0011;
pub(crate) const CONTROL_LEFT: u8 = 0b0000_0001;
#[cfg(windows)]
pub(crate) const CONTROL_RIGHT: u8 = 0b0000_0010;
pub(crate) const SHIFT_BITS: u8 = 0b0000_1100;
pub(crate) const SHIFT_LEFT: u8 = 0b0000_0100;
#[cfg(windows)]
pub(crate) const SHIFT_RIGHT: u8 = 0b0000_1000;
pub(crate) const ALT_BITS: u8 = 0b0011_0000;
pub(crate) const ALT_LEFT: u8 = 0b0001_0000;
#[cfg(windows)]
pub(crate) const ALT_RIGHT: u8 = 0b0010_0000;
pub(crate) const META_BITS: u8 = 0b1100_0000;
pub(crate) const META_LEFT: u8 = 0b0100_0000;
#[cfg(windows)]
pub(crate) const META_RIGHT: u8 = 0b1000_0000;
#[cfg(windows)]
const WHEEL_FLAG_CONTROL: usize = 0x0008;
#[cfg(windows)]
const WHEEL_FLAG_SHIFT: usize = 0x0004;

/// Modifier-key state captured with one native input event.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModifierState {
    bits: u8,
}

impl ModifierState {
    /// No modifier keys are pressed.
    pub const NONE: Self = Self { bits: 0 };
    /// Control held. Recorded as the left key; the accessors do not report
    /// which side was pressed.
    pub const CONTROL: Self = Self { bits: CONTROL_LEFT };
    /// Shift held, recorded as the left key.
    pub const SHIFT: Self = Self { bits: SHIFT_LEFT };
    /// Alt held, recorded as the left key.
    pub const ALT: Self = Self { bits: ALT_LEFT };
    /// The platform meta key held, recorded as the left key.
    pub const META: Self = Self { bits: META_LEFT };

    /// Returns whether Control was held for the event.
    #[must_use]
    pub const fn ctrl(self) -> bool {
        self.bits & CONTROL_BITS != 0
    }

    /// Returns whether Shift was held for the event.
    #[must_use]
    pub const fn shift(self) -> bool {
        self.bits & SHIFT_BITS != 0
    }

    /// Returns whether Alt was held for the event.
    #[must_use]
    pub const fn alt(self) -> bool {
        self.bits & ALT_BITS != 0
    }

    /// Returns whether the platform meta key was held for the event.
    #[must_use]
    pub const fn meta(self) -> bool {
        self.bits & META_BITS != 0
    }

    #[cfg(windows)]
    pub(crate) const fn set_bits(self, mask: u8, pressed: bool) -> Self {
        let bits = if pressed {
            self.bits | mask
        } else {
            self.bits & !mask
        };
        Self { bits }
    }

    #[cfg(windows)]
    pub(crate) const fn with_wheel_message_flags(self, wparam: usize) -> Self {
        let flags = wparam & 0xffff;
        let mut state = self.set_bits(CONTROL_BITS | SHIFT_BITS, false);
        if flags & WHEEL_FLAG_CONTROL != 0 {
            state = state.set_bits(CONTROL_BITS, true);
        }
        if flags & WHEEL_FLAG_SHIFT != 0 {
            state = state.set_bits(SHIFT_BITS, true);
        }
        state
    }
}

impl core::ops::BitOr for ModifierState {
    type Output = Self;

    /// The keys held in either state, so a host can describe a chord such as
    /// `ModifierState::CONTROL | ModifierState::SHIFT`.
    fn bitor(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }
}

impl core::ops::BitOrAssign for ModifierState {
    fn bitor_assign(&mut self, other: Self) {
        self.bits |= other.bits;
    }
}

/// Mouse button reported by a native pointer message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    /// Left mouse button.
    Left,
    /// Right mouse button.
    Right,
    /// Middle mouse button.
    Middle,
    /// First extended mouse button.
    X1,
    /// Second extended mouse button.
    X2,
}

/// Phase of a native text composition transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositionPhase {
    /// An IME started composing text.
    Started,
    /// An IME changed the uncommitted preedit text.
    Updated,
    /// An IME committed text into the control.
    Committed,
    /// An IME canceled its uncommitted preedit text.
    Canceled,
}

/// Value event translated from one native window message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WindowEvent {
    /// The user requested that the window close.
    CloseRequested,
    /// The host window completed destruction.
    Destroyed,
    /// The window received keyboard focus.
    FocusGained,
    /// The window lost keyboard focus.
    FocusLost,
    /// The pointer moved in client coordinates.
    PointerMove {
        /// Horizontal client coordinate.
        x: i32,
        /// Vertical client coordinate.
        y: i32,
    },
    /// A mouse button was pressed in client coordinates.
    PointerDown {
        /// Horizontal client coordinate.
        x: i32,
        /// Vertical client coordinate.
        y: i32,
        /// Pressed button.
        button: MouseButton,
    },
    /// The native window reported the second press of a double-click.
    ///
    /// This marker follows the corresponding PointerDown in the event
    /// queue. The operating system owns timing and hit-test policy.
    PointerDoubleClick {
        /// Horizontal client coordinate.
        x: i32,
        /// Vertical client coordinate.
        y: i32,
        /// Double-clicked button.
        button: MouseButton,
    },
    /// A mouse button was released in client coordinates.
    PointerUp {
        /// Horizontal client coordinate.
        x: i32,
        /// Vertical client coordinate.
        y: i32,
        /// Released button.
        button: MouseButton,
    },
    /// The host took pointer capture away without delivering a button release.
    PointerCaptureLost,
    /// A wheel rotated at client coordinates.
    ///
    /// Win32 reports wheel movement in signed multiples of `WHEEL_DELTA`;
    /// horizontal and vertical messages populate only their corresponding
    /// component. The modifier snapshot combines the wheel message flags with
    /// modifier transitions observed by this window.
    PointerWheel {
        /// Horizontal client coordinate.
        x: i32,
        /// Vertical client coordinate.
        y: i32,
        /// Signed horizontal wheel delta in Win32 units.
        delta_x: i16,
        /// Signed vertical wheel delta in Win32 units.
        delta_y: i16,
        /// Modifier keys held when the wheel message was received.
        modifiers: ModifierState,
    },
    /// A virtual key was pressed.
    KeyDown {
        /// Windows virtual-key value.
        virtual_key: u32,
        /// The message is an auto-repeat.
        repeated: bool,
        /// Modifier keys held when the key message was received.
        modifiers: ModifierState,
    },
    /// A virtual key was released.
    KeyUp {
        /// Windows virtual-key value.
        virtual_key: u32,
        /// Modifier keys still held after this key was released.
        modifiers: ModifierState,
    },
    /// Unicode text produced by the native message queue.
    TextInput {
        /// One scalar or replacement character; never an unmatched surrogate.
        character: char,
    },
    /// A bounded native IME composition update.
    TextComposition {
        /// Composition lifecycle phase.
        phase: CompositionPhase,
        /// Preedit or committed UTF-8 text; start and cancel carry an empty value.
        text: String,
    },
    /// The client size changed, including a minimized zero extent.
    Resized {
        /// Horizontal client extent.
        width: u32,
        /// Vertical client extent.
        height: u32,
    },
    /// The window crossed a display scale boundary.
    DpiChanged {
        /// Effective horizontal DPI reported by Windows.
        dpi: u32,
    },
    /// A screen reader or UI Automation client requested a typed action.
    AccessibilityAction {
        /// The bounded action request for the application to interpret.
        request: AccessibilityActionRequest,
    },
}

/// Maximum pending events retained for one native window.
pub const MAX_WINDOW_EVENTS: usize = 1_024;

/// Maximum UTF-16 code units retained for one native IME update.
pub const MAX_COMPOSITION_UNITS: usize = 4_096;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window_accessibility::AccessibilityAction;

    #[test]
    fn portable_input_preserves_chords_and_signed_coordinates() {
        let mut keys = ModifierState::CONTROL | ModifierState::SHIFT;
        keys |= ModifierState::META;
        assert!(keys.ctrl() && keys.shift() && keys.meta() && !keys.alt());
        assert_eq!(
            WindowEvent::PointerWheel {
                x: -16_777_217,
                y: 16_777_217,
                delta_x: -240,
                delta_y: 120,
                modifiers: keys,
            }
            .clone(),
            WindowEvent::PointerWheel {
                x: -16_777_217,
                y: 16_777_217,
                delta_x: -240,
                delta_y: 120,
                modifiers: keys,
            }
        );
        assert_eq!(MAX_WINDOW_EVENTS, 1024);
        assert_eq!(MAX_COMPOSITION_UNITS, 4096);
        let request = AccessibilityActionRequest {
            target_node: 7,
            action: AccessibilityAction::AdjustValue,
            value: None,
            delta: Some(-1),
        };
        assert_eq!(
            WindowEvent::AccessibilityAction {
                request: request.clone(),
            },
            WindowEvent::AccessibilityAction { request }
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_reexports_preserve_type_identity() {
        let event: crate::windows::window::WindowEvent = WindowEvent::FocusGained;
        assert_eq!(event, WindowEvent::FocusGained);
        let keys: crate::windows::window::ModifierState = ModifierState::SHIFT;
        assert!(keys.shift());
    }
}
