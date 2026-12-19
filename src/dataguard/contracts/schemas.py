SAMPLE_COLUMNS = ["sample_id", "source_index", "observed_label", "split", "relative_path_or_source_ref", "content_hash"]
FORBIDDEN = {"reference_label", "original_label", "corruption_type", "issue_types", "was_corrupted", "injected_family_id", "source_sample_id", "corruption_parameters", "is_label_issue"}
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
ACTIONS = {"KEEP", "REVIEW", "DEDUPLICATE", "QUARANTINE"}
