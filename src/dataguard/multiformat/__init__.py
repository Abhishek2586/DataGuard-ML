"""Multi-format dataset inspection, modality-specific quality adapters, and orchestration.

Preserves the verified DataGuard ML image pipeline unchanged while adding modular
adapters for text, tabular, and mixed-modality datasets inside ZIP archives.
"""

from dataguard.multiformat.orchestrator import (
    audit_multiformat_dataset,
    export_mixed_dataset_zip,
    import_multiformat_archive,
    run_modality_predictive_repair,
)
from dataguard.multiformat.tabular_adapter import (
    audit_tabular_dataset,
    export_tabular_zip,
    import_tabular_dataset_from_zip,
)
from dataguard.multiformat.text_adapter import (
    audit_text_dataset,
    export_text_zip,
    import_text_dataset_from_zip,
)
from dataguard.multiformat.zip_inspector import (
    ZipInspectionLimits,
    inspect_multiformat_archive,
)

__all__ = [
    "ZipInspectionLimits",
    "audit_multiformat_dataset",
    "audit_tabular_dataset",
    "audit_text_dataset",
    "export_mixed_dataset_zip",
    "export_tabular_zip",
    "export_text_zip",
    "import_multiformat_archive",
    "import_tabular_dataset_from_zip",
    "import_text_dataset_from_zip",
    "inspect_multiformat_archive",
    "run_modality_predictive_repair",
]
