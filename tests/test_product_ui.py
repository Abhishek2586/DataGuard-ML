"""Product journey and benchmark separation checks."""

import pandas as pd
from streamlit.testing.v1 import AppTest
from dataguard.utils.config import ROOT

PAGES = ["1_Start.py", "2_My_Dataset.py", "3_Data_Check.py", "4_Clean_and_Review.py",
         "5_Downloads.py", "6_Research_and_Validation.py", "7_History_and_Help.py"]


def app():
    return AppTest.from_file(str(ROOT / "app/Home.py"), default_timeout=120).run()


def visible(ui):
    return "\n".join(str(x.value) for kind in
                     ("title", "header", "subheader", "markdown", "caption", "info", "warning", "metric")
                     for x in ui.main.get(kind))


def test_primary_navigation_and_empty_state():
    assert sorted(p.name for p in (ROOT / "app/views").glob("*.py")) == PAGES
    ui = app()
    assert any(b.label == "Audit My Dataset" for b in ui.button)
    assert any(b.label == "Explore Demo & Research Results" for b in ui.button)
    assert "59.32%" not in visible(ui)
    for page in PAGES:
        ui.switch_page(f"views/{page}").run()
        assert not ui.exception, page


def test_upload_guidance_and_csv_validation():
    from app.components.product_app import _normalized_labels
    ui = app().switch_page("views/2_My_Dataset.py").run()
    assert {x.label for x in ui.get("file_uploader")} == {"Dataset ZIP", "Optional labels CSV file"}
    assert _normalized_labels(b" Image file , Label \nimages/a.png,cat\n").startswith(
        b"relative_path,observed_label\r\nimages/a.png,cat")
    try:
        _normalized_labels(b"wrong,headers\na,b\n")
    except ValueError as error:
        assert "Image file and Label" in str(error)
    else:
        raise AssertionError("Bad headings were accepted")


def test_demo_flow_and_research_separation():
    ui = app()
    ui.session_state["workflow_dataset"] = "demo"
    for page in PAGES[1:]:
        ui.switch_page(f"views/{page}").run()
        assert not ui.exception, page
    ui.switch_page("views/4_Clean_and_Review.py").run()
    assert any(b.label == "Preview Changes" for b in ui.button)
    ui.session_state["workflow_version_demo"] = "midsem_v1"
    ui.switch_page("views/5_Downloads.py").run()
    assert any(b.label == "Prepare Clean Dataset Download" for b in ui.button)
    ui.switch_page("views/6_Research_and_Validation.py").run()
    assert "59.32%" in visible(ui) and "57.48%" in visible(ui)
    assert "Benchmark Oracle Simulation" in visible(ui)


def test_safe_copy_policy_and_class_cap():
    from app.components.product_app import safe_duplicate_decisions
    samples = pd.DataFrame({"sample_id": [f"s{i}" for i in range(26)],
                            "observed_label": [0] * 13 + [1] * 13,
                            "content_hash": ["same0", "same0"] + [f"x{i}" for i in range(11)] +
                                            ["same1", "same1"] + [f"y{i}" for i in range(11)]})
    state = pd.DataFrame({"sample_id": samples.sample_id, "selected": [True] * 26,
                          "effective_label": samples.observed_label})
    assert {x["sample_id"] for x in safe_duplicate_decisions(samples, state)} == {"s1", "s14"}
    state.loc[[1, 14], "selected"] = False
    assert safe_duplicate_decisions(samples, state) == []  # applying the same safe fix twice is a no-op
    state.loc[[1, 14], "selected"] = True
    samples.loc[14, "observed_label"] = 0
    state.loc[14, "effective_label"] = 0
    assert {x["sample_id"] for x in safe_duplicate_decisions(samples, state)} == {"s1"}


def test_review_draft_dynamic_field_and_skip(monkeypatch, tmp_path):
    monkeypatch.setattr("dataguard.review.drafts.ROOT", tmp_path)
    ui = app()
    ui.session_state["workflow_dataset"] = "demo"
    ui.session_state["workflow_version_demo"] = "midsem_v1"
    ui.switch_page("views/4_Clean_and_Review.py").run()
    next(x for x in ui.radio if x.label == "Choose a step").set_value("Optional review").run()
    assert any(x.label == "Skip Review & Download" for x in ui.button)
    assert any(x.label == "Next" for x in ui.button)
    next(x for x in ui.selectbox if x.label == "What should happen to this image?").select("RELABEL").run()
    assert any(x.label == "New label" for x in ui.selectbox)
    next(x for x in ui.selectbox if x.label == "What should happen to this image?").select("KEEP").run()
    assert not any(x.label == "New label" for x in ui.selectbox)
    next(x for x in ui.button if x.label == "Save Decision").click().run()
    assert not ui.exception
    assert len(ui.session_state["product_decisions_demo_midsem_v1"]) == 1


def test_upload_dataset_name_validation_and_session_state(monkeypatch, tmp_path):
    import io
    import zipfile
    from PIL import Image
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    import components.product_app as product_app

    monkeypatch.setattr(product_app, "IMPORTED", tmp_path / "imported")
    monkeypatch.setattr(product_app, "CUSTOM_AUDITS", tmp_path / "audits")
    monkeypatch.setattr(product_app, "CUSTOM_VERSIONS", tmp_path / "versions")

    img_buf = io.BytesIO()
    Image.new("RGB", (16, 16), (25, 50, 75)).save(img_buf, format="PNG")

    def make_zip(a_cls: str, b_cls: str) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"{a_cls}/a.png", img_buf.getvalue())
            zf.writestr(f"{b_cls}/b.png", img_buf.getvalue())
        return buf.getvalue()

    zip_a = make_zip("cat", "dog")
    zip_b = make_zip("car", "bus")

    # 1. Valid dataset names propagate cleanly to backend import
    for idx, (raw_name, expected_title, expected_prefix) in enumerate([
        ("CIFAR-10", "CIFAR-10", "CIFAR-10_"),
        ("DataGuard_Demo", "DataGuard_Demo", "DataGuard_Demo_"),
        ("My Dataset", "My Dataset", "My_Dataset_"),
        ("dataset123", "dataset123", "dataset123_"),
        ("  My Dataset  ", "My Dataset", "My_Dataset_"),
    ]):
        monkeypatch.setattr(product_app, "IMPORTED", tmp_path / f"imp_{idx}")
        ui = app().switch_page("views/2_My_Dataset.py").run()
        next(u for u in ui.get("file_uploader") if u.label == "Dataset ZIP").upload(
            "cats_and_dogs.zip", zip_a, "application/zip"
        ).run()
        next(t for t in ui.text_input if t.label == "Dataset name").set_value(raw_name)
        next(b for b in ui.button if b.label == "Validate Dataset").click().run()
        assert not ui.exception
        assert not [e.value for e in ui.error], raw_name
        assert any(expected_title in s.value for s in ui.success)
        ds_id = ui.session_state["workflow_dataset"].split(":", 1)[1]
        assert ds_id.startswith(expected_prefix)
        assert (tmp_path / f"imp_{idx}" / ds_id / "samples.parquet").is_file()

    # 2. Invalid names show clear validation error
    monkeypatch.setattr(product_app, "IMPORTED", tmp_path / "imp_invalid")
    ui = app().switch_page("views/2_My_Dataset.py").run()
    next(u for u in ui.get("file_uploader") if u.label == "Dataset ZIP").upload(
        "cats_and_dogs.zip", zip_a, "application/zip"
    ).run()
    for bad_name in ("", "   ", "!!!---___"):
        next(t for t in ui.text_input if t.label == "Dataset name").set_value(bad_name).run()
        next(b for b in ui.button if b.label == "Validate Dataset").click().run()
        assert not ui.exception
        assert any("Enter a dataset name with at least one letter or number." in e.value for e in ui.error)

    # 3. Uploading a new ZIP after clearing name resets to new suggested title instead of stale empty string
    next(u for u in ui.get("file_uploader") if u.label == "Dataset ZIP").upload(
        "cars.zip", zip_b, "application/zip"
    ).run()
    assert next(t for t in ui.text_input if t.label == "Dataset name").value == "Cars"

    # 4. Page switch + re-upload of same ZIP preserves/restores Dataset name cleanly
    ui.switch_page("views/1_Start.py").run()
    ui.switch_page("views/2_My_Dataset.py").run()
    next(u for u in ui.get("file_uploader") if u.label == "Dataset ZIP").upload(
        "cars.zip", zip_b, "application/zip"
    ).run()
    assert next(t for t in ui.text_input if t.label == "Dataset name").value == "Cars"
    next(b for b in ui.button if b.label == "Validate Dataset").click().run()
    assert not ui.exception
    assert not [e.value for e in ui.error]
    assert ui.session_state["workflow_dataset"].startswith("custom:Cars_")

    # 5. Re-uploading an already-imported ZIP+name surfaces existing dataset & clear duplicate guidance
    ui2 = app().switch_page("views/2_My_Dataset.py").run()
    next(u for u in ui2.get("file_uploader") if u.label == "Dataset ZIP").upload(
        "cars.zip", zip_b, "application/zip"
    ).run()
    assert any(b.label == "Open Existing Dataset" for b in ui2.button)
    next(b for b in ui2.button if b.label == "Validate Dataset").click().run()
    assert not ui2.exception
    assert any("already exists" in w.value for w in ui2.warning)
    # Changing the dataset name saves a separate copy cleanly
    next(t for t in ui2.text_input if t.label == "Dataset name").set_value("Cars Copy")
    next(b for b in ui2.button if b.label == "Validate Dataset").click().run()
    assert not ui2.exception
    assert ui2.session_state["workflow_dataset"].startswith("custom:Cars_Copy_")

    # 6. Corrupt image in ZIP surfaces the specific error reason directly
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("cat/a.png", img_buf.getvalue())
        zf.writestr("dog/corrupt.png", b"not_an_image")
    ui3 = app().switch_page("views/2_My_Dataset.py").run()
    next(u for u in ui3.get("file_uploader") if u.label == "Dataset ZIP").upload(
        "bad_img.zip", bad_buf.getvalue(), "application/zip"
    ).run()
    next(b for b in ui3.button if b.label == "Validate Dataset").click().run()
    assert not ui3.exception
    assert any("Unreadable image" in e.value for e in ui3.error)
