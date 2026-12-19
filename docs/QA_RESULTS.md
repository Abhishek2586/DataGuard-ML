# Mid-Sem QA results

- Full pipeline executed with configs/midsem.yaml: complete.
- Cached one-command replay: complete; saved prediction metrics and artifact integrity revalidated.
- `python -m pytest -q`: 24 passed (final run, 13.18 seconds).
- Real CIFAR-10 archive verified against torchvision's official MD5 c58f30108f718f92721af3b95e74349a.
- Full subset 5,000; observed occurrences 5,250; clean validation 1,000; official test 10,000.
- Truth-isolation contracts, duplicate-aware OOF provenance, normalized probabilities, sample-ID joins, unavailable components, class safeguards and immutable exports verified.
- Shuffled score rows preserve action routing; shuffled source rows preserve exclusion membership.
- All saved CNN test metrics exactly recomputed from prediction artifacts.
- Frozen demo artifact hashes verified.
- Streamlit AppTest loaded all four pages and Home without exceptions. Displayed overview metrics exactly match saved artifacts. Missing review reasons are rejected; valid session decisions persist.
- In-app browser verified overview, image/neighbor explorer, retention/review and measured comparison pages. Screenshots saved in review_assets/midsem.
- Windows archive extraction permissions initially caused a training failure; inherited workspace permissions were restored and the run completed. Recovered failure remains documented in run metadata/logs.

Test results establish this measured mid-sem milestone. They do not claim improved classification performance or completion of End-Sem features.
