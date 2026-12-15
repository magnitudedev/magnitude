//! Module capture for inspection and declaration discovery.
use seismic_lang::program::CheckedProgram;
pub use seismic_lang::source::LoadError;
use seismic_lang::source::{self, SourceFile, SourceSet};
pub(crate) use seismic_native_library::NATIVE_LIBRARY;
use std::path::PathBuf;

/// A source and its declarations frozen together with their native assets.
pub struct CapturedModule(source::SourceModule);

impl CapturedModule {
    pub fn path(&self) -> &std::path::Path {
        &self.0.path
    }

    pub fn checked(&self) -> &CheckedProgram {
        &self.0.checked
    }
}

/// Check file-local modules with the same native library used for execution.
pub fn checked_modules(paths: &[PathBuf]) -> Result<Vec<CapturedModule>, LoadError> {
    let modules = source::checked_modules(paths, NATIVE_LIBRARY, |_| {})?;
    if modules.is_empty() {
        return Err(LoadError::Invalid("no Seismic source files".into()));
    }
    Ok(modules.into_iter().map(CapturedModule).collect())
}

/// All checked entry names, including entries that require a protocol.
pub fn declarations(path: &str, source: &str) -> Result<Vec<String>, LoadError> {
    let checked = source::check_program(SourceSet::new(vec![SourceFile {
        path: path.to_owned(),
        text: source.to_owned(),
    }]))?;
    Ok(checked.program.entries().keys().cloned().collect())
}
