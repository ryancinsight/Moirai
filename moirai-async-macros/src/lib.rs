//! Attribute macro providing an async `main` for Moirai.
//!
//! Rust's entry point cannot itself be `async`, so something has to build
//! a runtime and block on the future. This crate supplies that shim for
//! Moirai, keeping executor construction out of user code.

#![deny(missing_docs)]

extern crate proc_macro;

use proc_macro::TokenStream;

/// Marks an `async fn main` as the program entry point.
///
/// Rewrites the annotated function into a synchronous `main` that builds an
/// `AsyncExecutor` and returns `executor.block_on(async move #block)`,
/// preserving attributes, visibility, and return type (`()`, `Result`,
/// `ExitCode`, or any `std::process::Termination` impl). Because `block_on`
/// requires `Future + Send + 'static`, futures holding `!Send` state across
/// `.await` are rejected at compile time.
///
/// The attribute takes no arguments and requires an `async fn main()` with no
/// parameters or generic parameters:
///
/// ```compile_fail
/// #[moirai_async_macros::main(worker_threads = 4)]
/// async fn main() {}
/// ```
///
/// ```compile_fail
/// #[moirai_async_macros::main]
/// fn main() {}
/// ```
///
/// ```compile_fail
/// #[moirai_async_macros::main]
/// async fn run() {}
/// ```
///
/// ```compile_fail
/// #[moirai_async_macros::main]
/// async fn main(_arg: u8) {}
/// ```
///
/// ```compile_fail
/// #[moirai_async_macros::main]
/// async fn main<T>() {}
/// ```
///
/// # Panics
///
/// The generated `main` panics if the executor cannot be created. That is
/// deliberate: it runs before any user code, so there is no state to
/// unwind and nothing useful to recover to.
#[proc_macro_attribute]
pub fn main(attr: TokenStream, item: TokenStream) -> TokenStream {
    let _ = syn::parse_macro_input!(attr as syn::parse::Nothing);
    let input = syn::parse_macro_input!(item as syn::ItemFn);

    let err = if input.sig.asyncness.is_none() {
        Some((
            input.sig.fn_token.span,
            "the `async` keyword is missing from the function declaration",
        ))
    } else if input.sig.ident != "main" {
        Some((
            input.sig.ident.span(),
            "the `#[moirai_async::main]` attribute can only be used on `fn main`",
        ))
    } else if !input.sig.inputs.is_empty() {
        Some((
            input
                .sig
                .inputs
                .first()
                .map_or(input.sig.ident.span(), |arg| {
                    syn::spanned::Spanned::span(arg)
                }),
            "the `main` function cannot accept arguments",
        ))
    } else if !input.sig.generics.params.is_empty() {
        Some((
            input
                .sig
                .generics
                .lt_token
                .map_or(input.sig.ident.span(), |t| t.span),
            "the `main` function cannot have generic parameters",
        ))
    } else {
        None
    };
    if let Some((span, msg)) = err {
        return syn::Error::new(span, msg).to_compile_error().into();
    }

    let fn_attrs = &input.attrs;
    let fn_vis = &input.vis;
    let fn_output = &input.sig.output;
    let fn_block = &input.block;

    quote::quote! {
        #(#fn_attrs)*
        #fn_vis fn main() #fn_output {
            let executor = moirai_async::executor::AsyncExecutor::new()
                .expect("Failed to create Moirai async executor");
            executor.block_on(async move #fn_block)
        }
    }
    .into()
}
