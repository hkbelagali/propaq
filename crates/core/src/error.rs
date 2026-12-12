//! Error type of the engine crate.

use std::fmt;

/// Failure of an engine operation.
#[derive(Debug)]
pub enum Error {
    /// An argument or a file holds an invalid value.
    Value(String),
    /// An operation failed while it ran, for example a compiled query.
    Runtime(String),
    /// An input or output operation failed.
    Io(std::io::Error),
    /// A callback outside the engine returned an error.
    External(Box<dyn std::error::Error + Send + Sync>),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(message) | Self::Runtime(message) => message.fmt(f),
            Self::Io(error) => error.fmt(f),
            Self::External(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::External(error) => Some(error.as_ref()),
            Self::Value(_) | Self::Runtime(_) => None,
        }
    }
}
impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
/// Result type of the engine crate.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn wrapped_errors_retain_their_source() {
        let io = Error::Io(std::io::Error::other("write failed"));
        let external = Error::External(Box::new(std::io::Error::other("callback failed")));
        assert_eq!(io.source().unwrap().to_string(), "write failed");
        assert_eq!(external.source().unwrap().to_string(), "callback failed");
        assert!(Error::Value("invalid value".into()).source().is_none());
    }
}
