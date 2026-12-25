use alloc::borrow::Cow;
use core::{
    error::Error,
    fmt::{self, Display, Write as _},
    result::Result as CoreResult,
};
use std::{io::Error as IoError, process, time::SystemTimeError};
pub(super) type Result<T> = CoreResult<T, AppError>;
pub(super) struct AppError {
    message: Cow<'static, str>,
    source: Option<Box<dyn Error + Send + Sync>>,
}
struct ControlEscapingWriter<'formatter, 'output>(&'formatter mut fmt::Formatter<'output>);
impl AppError {
    #[cold]
    #[inline(never)]
    #[optimize(size)]
    pub(super) fn context(
        context: impl Into<Cow<'static, str>>,
        source: impl Error + Send + Sync + 'static,
    ) -> Self {
        Self {
            message: context.into(),
            source: Some(Box::new(source)),
        }
    }
    #[cold]
    #[inline(never)]
    #[optimize(size)]
    pub(super) fn message(message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            message: message.into(),
            source: None,
        }
    }
    #[cold]
    #[inline(never)]
    #[optimize(size)]
    pub(super) fn prefixed_ref(prefix: &'static str, source: &Self) -> Self {
        Self::message(if prefix.is_empty() {
            format!("{source}")
        } else {
            format!("{prefix}: {source}")
        })
    }
}
impl Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", terminal_safe(self.message.as_ref()))?;
        if let Some(source) = self.source.as_ref() {
            write!(f, ": {}", terminal_safe(source))?;
        }
        Ok(())
    }
}
impl fmt::Write for ControlEscapingWriter<'_, '_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let (mut remaining, mut consumed) = (s, 0_usize);
        for (index, character) in s.char_indices() {
            if character.is_control()
                || matches!(
                    character,
                    '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
                )
            {
                let (plain, escaped_tail) = remaining.split_at(index.strict_sub(consumed));
                if !plain.is_empty() {
                    self.0.write_str(plain)?;
                }
                write!(self.0, "{}", character.escape_debug())?;
                let char_len = character.len_utf8();
                remaining = escaped_tail.split_at(char_len).1;
                consumed = index.strict_add(char_len);
            }
        }
        if remaining.is_empty() {
            Ok(())
        } else {
            self.0.write_str(remaining)
        }
    }
}
impl fmt::Debug for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}
impl Error for AppError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| -> &(dyn Error + 'static) { source })
    }
}
impl From<String> for AppError {
    fn from(value: String) -> Self {
        Self::message(value)
    }
}
impl From<&'static str> for AppError {
    fn from(value: &'static str) -> Self {
        Self::message(value)
    }
}
impl From<IoError> for AppError {
    fn from(source: IoError) -> Self {
        Self::context("I/O 오류", source)
    }
}
impl From<SystemTimeError> for AppError {
    fn from(source: SystemTimeError) -> Self {
        Self::context("시스템 시간 오류", source)
    }
}
#[inline]
pub(super) fn or_abort<T>(value: Option<T>) -> T {
    value.unwrap_or_else(|| process::abort())
}
pub(super) const fn terminal_safe<T>(value: &T) -> impl Display + '_
where
    T: Display + ?Sized,
{
    fmt::from_fn(move |formatter| write!(&mut ControlEscapingWriter(formatter), "{value}"))
}
