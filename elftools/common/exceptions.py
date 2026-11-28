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


class TrustedDWARFError(ELFError):
    """A trusted DWARF session refused an object or a reference edge.

    The message always names the offending object and, when the failure
    happened while following a link, the full reference chain. The optional
    attributes make the same information available to callers that do not
    want to parse the message.
    """

    def __init__(
        self,
        message: str,
        *,
        object_id: str | None = None,
        chain: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(message)
        self.object_id = object_id
        # Human-readable chain of "referrer -[section 'name']-> target"
        # fragments, starting at the session root.
        self.chain = chain

class DWARFError(Exception):
    pass
