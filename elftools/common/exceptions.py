#-------------------------------------------------------------------------------
# elftools: common/exceptions.py
#
# Exception classes for elftools
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
class ELFError(Exception):
    pass


class ELFAddressConflictError(ELFError):
    """Two PT_LOAD mappings disagree at the same virtual address."""

    def __init__(
        self,
        message: str,
        *,
        address: int | None = None,
        segment_indices: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.address = address
        self.conflict_address = address
        self.segment_indices = segment_indices


class ELFVirtualAddressConflictError(ELFAddressConflictError):
    """Compatibility alias for ELFAddressConflictError."""


class ELFRelocationError(ELFError):
    pass

class ELFParseError(ELFError):
    pass

class ELFCompressionError(ELFError):
    pass

class DWARFError(Exception):
    pass
