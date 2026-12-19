//! WebView2 callback registration and bounded event translation.

use std::{io, rc::Rc};

use webview2_com::Microsoft::Web::WebView2::Win32::{
    COREWEBVIEW2_PERMISSION_KIND, COREWEBVIEW2_PERMISSION_STATE_DENY, ICoreWebView2,
    ICoreWebView2NavigationCompletedEventHandler, ICoreWebView2NavigationStartingEventHandler,
    ICoreWebView2NewWindowRequestedEventHandler, ICoreWebView2PermissionRequestedEventArgs3,
    ICoreWebView2PermissionRequestedEventHandler, ICoreWebView2WebMessageReceivedEventHandler,
};
use webview2_com::{
    NavigationCompletedEventHandler, NavigationStartingEventHandler,
    NewWindowRequestedEventHandler, PermissionRequestedEventHandler,
    WebMessageReceivedEventHandler,
};
use windows::core::{BOOL, Interface, PWSTR};

use super::super::event::{WebViewEvent, WebViewPermission};
use super::error::{callback_context, callback_error, closed_error, push_event, windows_error};
use super::text::{read_task_mem_message, read_task_mem_uri};
use super::view::WebViewHost;

/// Outcome of one navigation-callback invocation: whether WebView2 must
/// cancel, and which event to queue. `None` is an unreadable URI (over the
/// UTF-16 bound, null, or undecodable): deny it, and record the denial
/// without a URI rather than failing open.
fn navigation_outcome(uri: Option<String>, allowed: bool) -> (bool, WebViewEvent) {
    match uri {
        None => (
            true,
            WebViewEvent::NavigationRejected {
                context: "navigation",
            },
        ),
        Some(uri) => (!allowed, WebViewEvent::NavigationStarting { uri, allowed }),
    }
}

/// Event for one new-window invocation. Popups are always denied, so the
/// handled flag is unconditional; `None` is an unreadable URI, denied with a
/// rejection event instead of the URI-carrying one.
fn new_window_outcome(uri: Option<String>) -> WebViewEvent {
    match uri {
        None => WebViewEvent::NavigationRejected {
            context: "new-window",
        },
        Some(uri) => WebViewEvent::NewWindowDenied { uri },
    }
}

impl WebViewHost {
    pub(super) fn install_callbacks(&mut self) -> io::Result<()> {
        let webview = self.webview.as_ref().ok_or_else(closed_error)?.clone();
        let state = Rc::clone(&self.state);
        let current_uri = Rc::clone(&self.current_uri);
        let policy = self.config.clone();
        let navigation = NavigationStartingEventHandler::create(Box::new(move |_sender, args| {
            let Some(args) = args else {
                return Err(callback_error(
                    "WebView2 navigation callback omitted arguments",
                ));
            };
            // Deny before every fallible inspection, mirroring the permission
            // handler below. Both flags default to FALSE and are the event's
            // only output channel, so any `?` after this point must run with
            // cancellation already in effect — otherwise an over-long or
            // invalid URI fails open and the navigation proceeds unpoliced.
            // SAFETY: `args` is a live COM event-args pointer supplied by WebView2 for this callback.
            unsafe { args.SetCancel(true)? };
            let mut raw_uri = PWSTR::null();
            // SAFETY: `args` is a live COM event-args pointer and `raw_uri` is a valid out-parameter.
            unsafe { args.Uri(&mut raw_uri)? };
            // SAFETY: the WebView2 getter above transferred ownership of a
            // task-memory string (or left the pointer null) that nothing else frees.
            let uri = unsafe { read_task_mem_uri(raw_uri) }.ok();
            let allowed = uri.as_deref().is_some_and(|uri| policy.allows(uri));
            let (cancel, event) = navigation_outcome(uri, allowed);
            if !cancel {
                // SAFETY: `args` is a live COM event-args pointer supplied by WebView2 for this callback.
                unsafe { args.SetCancel(false)? };
            }
            if let WebViewEvent::NavigationStarting { uri, .. } = &event {
                if let Ok(mut current) = current_uri.try_borrow_mut() {
                    current.clear();
                    current.push_str(uri);
                } else {
                    return Err(callback_error(
                        "WebView2 navigation state is already borrowed",
                    ));
                }
            }
            push_event(&state, event)
        }));
        let mut navigation_token = 0;
        // SAFETY: `webview`, `&navigation`, and `&mut navigation_token` are valid COM inputs/out-param.
        unsafe {
            webview
                .add_NavigationStarting(&navigation, &mut navigation_token)
                .map_err(windows_error)?;
        }
        self.callbacks.navigation_starting = Some((navigation_token, navigation));

        let state = Rc::clone(&self.state);
        let current_uri = Rc::clone(&self.current_uri);
        let completed = NavigationCompletedEventHandler::create(Box::new(move |_sender, args| {
            let Some(args) = args else {
                return Err(callback_error(
                    "WebView2 completion callback omitted arguments",
                ));
            };
            let mut success = BOOL(0);
            // SAFETY: `args` is a live COM event-args pointer and `success` is a valid out-parameter.
            unsafe { args.IsSuccess(&mut success)? };
            let uri = current_uri
                .try_borrow()
                .map_err(|_| callback_error("WebView2 navigation state is already borrowed"))?
                .clone();
            push_event(
                &state,
                WebViewEvent::NavigationCompleted {
                    uri,
                    success: success.as_bool(),
                },
            )
        }));
        let mut completed_token = 0;
        // SAFETY: `webview`, `&completed`, and `&mut completed_token` are valid COM inputs/out-param.
        unsafe {
            webview
                .add_NavigationCompleted(&completed, &mut completed_token)
                .map_err(windows_error)?;
        }
        self.callbacks.navigation_completed = Some((completed_token, completed));

        let state = Rc::clone(&self.state);
        let new_window = NewWindowRequestedEventHandler::create(Box::new(move |_sender, args| {
            let Some(args) = args else {
                return Err(callback_error(
                    "WebView2 new-window callback omitted arguments",
                ));
            };
            // Handle before every fallible inspection: popups are always
            // denied, and the flag defaults to FALSE, so any `?` after this
            // point must run with handling already in effect — otherwise an
            // over-long URI fails open into the runtime's default popup.
            // SAFETY: `args` is a live COM event-args pointer supplied by WebView2 for this callback.
            unsafe { args.SetHandled(true)? };
            let mut raw_uri = PWSTR::null();
            // SAFETY: `args` is a live COM event-args pointer and `raw_uri` is a valid out-parameter.
            unsafe { args.Uri(&mut raw_uri)? };
            // SAFETY: the WebView2 getter above transferred ownership of a
            // task-memory string (or left the pointer null) that nothing else frees.
            let uri = unsafe { read_task_mem_uri(raw_uri) }.ok();
            push_event(&state, new_window_outcome(uri))
        }));
        let mut new_window_token = 0;
        // SAFETY: `webview`, `&new_window`, and `&mut new_window_token` are valid COM inputs/out-param.
        unsafe {
            webview
                .add_NewWindowRequested(&new_window, &mut new_window_token)
                .map_err(windows_error)?;
        }
        self.callbacks.new_window = Some((new_window_token, new_window));

        let state = Rc::clone(&self.state);
        let permission = PermissionRequestedEventHandler::create(Box::new(move |_sender, args| {
            let Some(args) = args else {
                return Err(callback_error(
                    "WebView2 permission callback omitted arguments",
                ));
            };
            // Deny before every fallible inspection. Profile persistence is
            // disabled for this actual request. Browser request coalescing
            // inside a document is separate from persistence in the profile;
            // an API call does not itself prove another native callback.
            // SAFETY: `args` is a live COM event-args pointer supplied by WebView2 for this callback.
            unsafe { args.SetState(COREWEBVIEW2_PERMISSION_STATE_DENY) }
                .map_err(|error| callback_context("WebView2 permission DENY", error))?;
            let persistence = args
                .cast::<ICoreWebView2PermissionRequestedEventArgs3>()
                .map_err(|error| {
                    callback_context("WebView2 permission persistence interface", error)
                })?;
            // SAFETY: `persistence` is a live queried COM interface pointer for this callback.
            unsafe { persistence.SetSavesInProfile(false) }.map_err(|error| {
                callback_context("WebView2 disable saved permission decision", error)
            })?;
            let mut raw_uri = PWSTR::null();
            // SAFETY: `args` is a live COM event-args pointer and `raw_uri` is a valid out-parameter.
            unsafe { args.Uri(&mut raw_uri) }
                .map_err(|error| callback_context("WebView2 permission URI getter", error))?;
            // SAFETY: the WebView2 getter above transferred ownership of a
            // task-memory string (or left the pointer null) that nothing else frees.
            let uri = unsafe { read_task_mem_uri(raw_uri) }
                .map_err(|error| callback_context("WebView2 permission callback URI", error))?;
            let mut kind = COREWEBVIEW2_PERMISSION_KIND::default();
            // SAFETY: `args` is a live COM event-args pointer and `kind` is a valid out-parameter.
            unsafe { args.PermissionKind(&mut kind) }
                .map_err(|error| callback_context("WebView2 permission kind getter", error))?;
            let mut user_initiated = BOOL(0);
            // SAFETY: `args` is a live COM event-args pointer and `user_initiated` is a valid out-parameter.
            unsafe { args.IsUserInitiated(&mut user_initiated) }.map_err(|error| {
                callback_context("WebView2 permission activation getter", error)
            })?;
            push_event(
                &state,
                WebViewEvent::PermissionDenied {
                    uri,
                    permission: WebViewPermission::from_raw(kind.0),
                    user_initiated: user_initiated.as_bool(),
                },
            )
        }));
        let mut permission_token = 0;
        // SAFETY: `webview`, `&permission`, and `&mut permission_token` are valid COM inputs/out-param.
        unsafe {
            webview
                .add_PermissionRequested(&permission, &mut permission_token)
                .map_err(windows_error)?;
        }
        self.callbacks.permission_requested = Some((permission_token, permission));

        let state = Rc::clone(&self.state);
        let policy = self.config.clone();
        let message = WebMessageReceivedEventHandler::create(Box::new(move |_sender, args| {
            let Some(args) = args else {
                return Err(callback_error(
                    "WebView2 message callback omitted arguments",
                ));
            };
            let mut raw_source = PWSTR::null();
            // SAFETY: `args` is a live COM event-args pointer and `raw_source` is a valid out-parameter.
            unsafe { args.Source(&mut raw_source)? };
            // SAFETY: the WebView2 getter above transferred ownership of a
            // task-memory string (or left the pointer null) that nothing else frees.
            let source = unsafe { read_task_mem_uri(raw_source) }
                .map_err(|error| callback_context("WebView2 message callback source URI", error))?;
            let mut raw_message = PWSTR::null();
            // SAFETY: `args` is a live COM event-args pointer and `raw_message` is a valid out-parameter.
            unsafe { args.WebMessageAsJson(&mut raw_message)? };
            // SAFETY: the WebView2 getter above transferred ownership of a
            // task-memory string (or left the pointer null) that nothing else frees.
            let json = unsafe { read_task_mem_message(raw_message) }
                .map_err(|error| callback_context("WebView2 message callback JSON", error))?;
            if !policy.allows(&source) {
                return push_event(&state, WebViewEvent::MessageRejected { source });
            }
            push_event(&state, WebViewEvent::Message { source, json })
        }));
        let mut message_token = 0;
        // SAFETY: `webview`, `&message`, and `&mut message_token` are valid COM inputs/out-param.
        unsafe {
            webview
                .add_WebMessageReceived(&message, &mut message_token)
                .map_err(windows_error)?;
        }
        self.callbacks.message = Some((message_token, message));
        Ok(())
    }
}

pub(super) fn remove_navigation_starting(
    webview: &ICoreWebView2,
    callback: &mut Option<(i64, ICoreWebView2NavigationStartingEventHandler)>,
    first_error: &mut Option<io::Error>,
) {
    if let Some((token, _handler)) = callback.take()
        && let Err(error) =
            // SAFETY: `webview` is live and `token` was returned by `add_NavigationStarting`.
            unsafe { webview.remove_NavigationStarting(token) }.map_err(windows_error)
    {
        first_error.get_or_insert(error);
    }
}

pub(super) fn remove_navigation_completed(
    webview: &ICoreWebView2,
    callback: &mut Option<(i64, ICoreWebView2NavigationCompletedEventHandler)>,
    first_error: &mut Option<io::Error>,
) {
    if let Some((token, _handler)) = callback.take()
        && let Err(error) =
            // SAFETY: `webview` is live and `token` was returned by `add_NavigationCompleted`.
            unsafe { webview.remove_NavigationCompleted(token) }.map_err(windows_error)
    {
        first_error.get_or_insert(error);
    }
}

pub(super) fn remove_new_window(
    webview: &ICoreWebView2,
    callback: &mut Option<(i64, ICoreWebView2NewWindowRequestedEventHandler)>,
    first_error: &mut Option<io::Error>,
) {
    if let Some((token, _handler)) = callback.take()
        && let Err(error) =
            // SAFETY: `webview` is live and `token` was returned by `add_NewWindowRequested`.
            unsafe { webview.remove_NewWindowRequested(token) }.map_err(windows_error)
    {
        first_error.get_or_insert(error);
    }
}

pub(super) fn remove_permission_requested(
    webview: &ICoreWebView2,
    callback: &mut Option<(i64, ICoreWebView2PermissionRequestedEventHandler)>,
    first_error: &mut Option<io::Error>,
) {
    if let Some((token, _handler)) = callback.take()
        && let Err(error) =
            // SAFETY: `webview` is live and `token` was returned by `add_PermissionRequested`.
            unsafe { webview.remove_PermissionRequested(token) }.map_err(windows_error)
    {
        first_error.get_or_insert(error);
    }
}

pub(super) fn remove_message(
    webview: &ICoreWebView2,
    callback: &mut Option<(i64, ICoreWebView2WebMessageReceivedEventHandler)>,
    first_error: &mut Option<io::Error>,
) {
    if let Some((token, _handler)) = callback.take()
        && let Err(error) =
            // SAFETY: `webview` is live and `token` was returned by `add_WebMessageReceived`.
            unsafe { webview.remove_WebMessageReceived(token) }.map_err(windows_error)
    {
        first_error.get_or_insert(error);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::config::MAX_WEBVIEW_URI_UNITS;
    use super::{WebViewEvent, navigation_outcome, new_window_outcome};

    /// A URI one unit past the bounded read is exactly what the native layer
    /// hands the pure outcome as `None`; assert the premise, not just the branch.
    fn over_limit_uri() -> String {
        let uri = format!(
            "https://evil.example/?{}",
            "a".repeat(MAX_WEBVIEW_URI_UNITS)
        );
        assert!(
            uri.encode_utf16().count() > MAX_WEBVIEW_URI_UNITS,
            "the over-limit fixture must exceed the bounded read"
        );
        uri
    }

    #[test]
    fn over_limit_navigation_is_cancelled_with_a_rejection_event() {
        // `None` is the bounded read's verdict on the URI above: the handler
        // must cancel (fail closed) and queue a rejection the application can
        // see, never let the navigation proceed silently.
        let _long = over_limit_uri();
        let (cancel, event) = navigation_outcome(None, false);
        assert!(cancel, "an unreadable navigation URI must cancel");
        assert_eq!(
            event,
            WebViewEvent::NavigationRejected {
                context: "navigation"
            },
            "an unreadable navigation URI must queue a rejection event"
        );
    }

    #[test]
    fn allowed_navigation_is_not_cancelled() {
        let (cancel, event) =
            navigation_outcome(Some("file:///C:/app/index.html".to_string()), true);
        assert!(!cancel, "an allowed navigation must proceed");
        assert_eq!(
            event,
            WebViewEvent::NavigationStarting {
                uri: "file:///C:/app/index.html".to_string(),
                allowed: true,
            }
        );
    }

    #[test]
    fn denied_navigation_is_cancelled_with_its_uri() {
        let (cancel, event) = navigation_outcome(Some("https://evil.example/x".to_string()), false);
        assert!(cancel, "a disallowed navigation must cancel");
        assert_eq!(
            event,
            WebViewEvent::NavigationStarting {
                uri: "https://evil.example/x".to_string(),
                allowed: false,
            }
        );
    }

    #[test]
    fn over_limit_popup_is_handled_with_a_rejection_event() {
        // `window.open` with an over-limit URI: handled (no default popup)
        // and reported, with no URI to leak back to the application.
        let _long = over_limit_uri();
        assert_eq!(
            new_window_outcome(None),
            WebViewEvent::NavigationRejected {
                context: "new-window"
            },
            "an unreadable popup URI must queue a rejection event"
        );
    }

    #[test]
    fn popup_with_a_readable_uri_is_denied_with_its_uri() {
        assert_eq!(
            new_window_outcome(Some("https://evil.example/x".to_string())),
            WebViewEvent::NewWindowDenied {
                uri: "https://evil.example/x".to_string(),
            }
        );
    }
}
