"""Application errors. Messages must be safe to show and to log: no patient identifiers."""


class WorkbenchError(Exception):
    """Base error."""


class DicomImportError(WorkbenchError):
    """The folder or archive cannot be read as a supported CT series."""


class UnsupportedSeriesError(DicomImportError):
    """The series is recognised but its acquisition format is not supported."""


class GeometryError(WorkbenchError):
    """Image geometry is missing, inconsistent, or cannot be interpreted safely."""


class ModelError(WorkbenchError):
    """A segmentation model is missing, unlicensed, or incompatible."""


class InferenceError(WorkbenchError):
    """The segmentation model ran and failed."""
