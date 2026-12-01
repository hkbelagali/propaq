use std::fmt;

#[derive(Debug)]
pub enum Error {
    Value(String),
    Runtime(String),
    Io(std::io::Error),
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
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
