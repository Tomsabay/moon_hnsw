///|
/// Structured errors raised by `moon_hnsw` operations.
#derive(Debug, Eq)
pub(all) suberror HnswError {
  DimensionMismatch(String)
  DuplicateId(String)
  IdNotFound(String)
  InvalidConfig(String)
  InvalidBinary(String)
  InvalidArgument(String)
}

///|
pub impl Show for HnswError with fn output(self, logger) {
  let msg = match self {
    DimensionMismatch(m) => "DimensionMismatch(\{m})"
    DuplicateId(m) => "DuplicateId(\{m})"
    IdNotFound(m) => "IdNotFound(\{m})"
    InvalidConfig(m) => "InvalidConfig(\{m})"
    InvalidBinary(m) => "InvalidBinary(\{m})"
    InvalidArgument(m) => "InvalidArgument(\{m})"
  }
  logger.write_string(msg)
}
