# Mid-Sem progress report

DataGuard ML — Evidence-Guided Image Dataset Auditing and Reversible Repair
CSE (AI & ML), VIT Pune · Semester 5 · Group A2

Team: Pranav Bhandare, Sanskar Bhandari, Abhishek Bhangdiya, Krushnmegh Chakke.

The team implemented and executed a complete mid-sem vertical slice. A deterministic class-stratified CIFAR-10 audit subset of 5,000 images uses stable sample IDs. Controlled benchmark scenarios include 500 label flips, 250 exact appended copies and 250 blurred source images. The reference answer table is separated from detector-visible artifacts. Clean validation comprises 1,000 images reserved outside the audit subset; the official 10,000-image test set remains untouched.

Frozen pretrained ResNet-18 embeddings, decoded image hashes, chunked cosine neighbor search, Isolation Forest, MiniBatchKMeans context and duplicate-aware three-fold logistic-regression probabilities feed Cleanlab label evidence. Signals join by sample ID into a common evidence table. Transparent priority components and a heuristic audit trust index drive a keep/review/deduplicate/quarantine policy. The first immutable selection version retains 5,000 occurrences, excludes 250 verified redundant copies, preserves source bytes and observed labels, and includes class-retention checks.

Three matched five-epoch CNN conditions completed with seed 42. Official test accuracy was 40.95% for original-reference data, 39.79% for corrupted data and 38.30% for the conservatively cleaned data. No improvement is claimed; suspected label errors remain selected for review. Saved predictions reproduce the reported metrics. The Streamlit dashboard reads measured frozen artifacts and supports image evidence exploration, session review, retention preview and new version export.

Mid-Sem represents the planned 32–40% foundation and working integration milestone, not a measured percentage of total engineering effort. End-Sem work includes CIFAR-10N, matched single-signal and random-removal baselines, multiple seeds, richer review/relabel/restore history, rollback, custom dataset import/export, ablations and research documentation.
