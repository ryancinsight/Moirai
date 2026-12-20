//! Integration tests for `#[moirai_async::main]` return-type preservation.

use std::process::{ExitCode, Termination};

mod unit_main {
    #[moirai_async::main]
    pub(super) async fn main() {}
}

mod ok_result_main {
    fn step() -> Result<(), String> {
        Ok(())
    }

    #[moirai_async::main]
    pub(super) async fn main() -> Result<(), String> {
        step()?;
        Ok(())
    }
}

mod err_result_main {
    #[moirai_async::main]
    pub(super) async fn main() -> Result<(), String> {
        Err("fatal: config missing".to_string())?;
        Ok(())
    }
}

mod exit_code_main {
    #[moirai_async::main]
    pub(super) async fn main() -> std::process::ExitCode {
        std::process::ExitCode::from(42)
    }
}

#[test]
fn main_macro_preserves_return_types_and_question_mark() {
    unit_main::main();
    assert!(ok_result_main::main().is_ok());
    let err = err_result_main::main();
    assert_eq!(
        err.as_ref().err().map(String::as_str),
        Some("fatal: config missing")
    );
    assert_eq!(
        format!("{:?}", err.report()),
        format!("{:?}", ExitCode::FAILURE)
    );
    assert_eq!(
        format!("{:?}", exit_code_main::main()),
        format!("{:?}", ExitCode::from(42))
    );
}
