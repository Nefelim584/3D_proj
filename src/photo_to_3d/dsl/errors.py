"""Exceptions raised by the Geometric DSL."""


class DSLError(Exception):
    """Base exception for all Geometric DSL errors."""
    pass


class DuplicateNameError(DSLError):
    """Raised when an object with an existing name is added to the scene."""
    pass


class ObjectNotFoundError(DSLError):
    """Raised when an operation targets an object name that does not exist."""
    pass


class HierarchyCycleError(DSLError):
    """Raised when setting a parent creates a circular dependency."""
    pass


class InvalidGeometryError(DSLError):
    """Raised when primitive dimensions are negative or zero."""
    pass
