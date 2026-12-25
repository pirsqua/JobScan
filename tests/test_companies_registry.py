from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from jobscan.companies import RegistryImportError, import_registry, parse_registry_file
from jobscan.db import Database
from jobscan.models import AtsType, CompanyClassification, RawPosting
from jobscan.normalize import normalize_posting
from tests.fakes import make_evaluation, make_interest

CSV_CONTENT = """name,domain,careers_url,ats_type,board_id,classification,discovery_source,notes
Vandelay Industries,vandelay.example,https://vandelay.example/careers,greenhouse,vandelay,product,manual,Known good employer
Staffco,staffco.example,https://staffco.example/careers,lever,staffco,consulting,manual,Confirmed staffing agency
"""

YAML_CONTENT = """
companies:
  - name: Widgets Inc
    domain: widgets.example
    ats_type: ashby
    board_id: widgets
    discovery_source: manual
"""


class TestRegistryImport:
    def test_csv_import(self, tmp_path: Path, db: Database):
        path = tmp_path / "companies.csv"
        path.write_text(CSV_CONTENT, encoding="utf-8")

        processed, total, deactivated = import_registry(db, path)

        assert processed == 2
        assert total == 2
        assert deactivated == 0
        companies = {c.board_id: c for c in db.list_companies(active_only=False)}
        assert companies["vandelay"].ats_type == AtsType.GREENHOUSE
        assert companies["staffco"].classification == CompanyClassification.CONSULTING

    def test_yaml_import(self, tmp_path: Path, db: Database):
        path = tmp_path / "companies.yaml"
        path.write_text(YAML_CONTENT, encoding="utf-8")

        processed, _total, _ = import_registry(db, path)

        assert processed == 1
        companies = db.list_companies(active_only=False)
        assert companies[0].board_id == "widgets"
        assert companies[0].ats_type == AtsType.ASHBY

    def test_applied_flag_defaults_false_and_round_trips_true(self, tmp_path: Path, db: Database):
        # `applied` is independent of any fit/culture scoring — a candidate's own application
        # history always wins, so it needs to survive import and DB round-trips accurately.
        path = tmp_path / "companies.csv"
        path.write_text(
            "name,ats_type,board_id,applied\n"
            "NotApplied Co,greenhouse,notapplied,\n"
            "Applied Co,greenhouse,appliedco,true\n",
            encoding="utf-8",
        )
        import_registry(db, path)
        by_name = {c.name: c for c in db.list_companies(active_only=False)}
        assert by_name["NotApplied Co"].applied is False
        assert by_name["Applied Co"].applied is True

    def test_culture_score_round_trips_and_updates_on_reimport(self, tmp_path: Path, db: Database):
        path = tmp_path / "companies.yaml"
        path.write_text(
            "- {name: Scored Co, ats_type: greenhouse, board_id: scored, culture_score: 7.5, culture_confidence: medium}\n"
            "- {name: Unscored Co, ats_type: greenhouse, board_id: unscored, culture_score: null, culture_confidence: none, culture_basis: 'unscored — no reviews', culture_checked: 2026-11-25}\n"
            "- {name: Plain Co, ats_type: greenhouse, board_id: plain}\n",
            encoding="utf-8",
        )
        import_registry(db, path)
        by_name = {c.name: c for c in db.list_companies(active_only=False)}
        assert (by_name["Scored Co"].culture_score, by_name["Scored Co"].culture_confidence) == (
            7.5,
            "medium",
        )
        unscored = by_name["Unscored Co"]
        assert (unscored.culture_score, unscored.culture_basis, unscored.culture_checked) == (
            None,
            "unscored — no reviews",
            date(2026, 11, 25),
        )
        assert (
            by_name["Plain Co"].culture_score is None
            and by_name["Plain Co"].culture_confidence is None
            and by_name["Plain Co"].culture_basis is None
            and by_name["Plain Co"].culture_checked is None
        )

        path.write_text(
            "- {name: Scored Co, ats_type: greenhouse, board_id: scored, culture_score: 4, culture_confidence: high}\n",
            encoding="utf-8",
        )
        import_registry(db, path)
        rescored = next(c for c in db.list_companies(active_only=False) if c.name == "Scored Co")
        assert (rescored.culture_score, rescored.culture_confidence) == (4.0, "high")

    @pytest.mark.parametrize("value", ["great", 11, -1])
    def test_culture_score_must_be_a_number_from_0_to_10(self, tmp_path: Path, value):
        path = tmp_path / "companies.yaml"
        path.write_text(
            f"- {{name: Bad Co, ats_type: greenhouse, board_id: bad, culture_score: {value}}}\n",
            encoding="utf-8",
        )
        with pytest.raises(RegistryImportError, match="culture_score"):
            parse_registry_file(path)

    def test_culture_checked_reads_a_quoted_date_and_rejects_anything_else(self, tmp_path: Path):
        path = tmp_path / "companies.yaml"
        path.write_text(
            "- {name: Quoted Co, ats_type: greenhouse, board_id: quoted, culture_checked: '2026-11-25'}\n",
            encoding="utf-8",
        )
        assert parse_registry_file(path)[0].culture_checked == date(2026, 11, 25)

        path.write_text(
            "- {name: Bad Co, ats_type: greenhouse, board_id: bad, culture_checked: last week}\n",
            encoding="utf-8",
        )
        with pytest.raises(RegistryImportError, match="culture_checked"):
            parse_registry_file(path)

    def test_reimport_updates_rather_than_duplicates(self, tmp_path: Path, db: Database):
        path = tmp_path / "companies.csv"
        path.write_text(CSV_CONTENT, encoding="utf-8")
        import_registry(db, path)
        _, total, _ = import_registry(db, path)
        assert total == 2

    def test_a_company_moved_to_another_board_keeps_its_row(
        self, tmp_path: Path, db: Database, settings
    ):
        # Observed: five companies went from `custom` (keyed by
        # domain) to real boards, and the import added five rows beside five empty old ones.
        path = tmp_path / "companies.csv"
        path.write_text(CSV_CONTENT, encoding="utf-8")
        import_registry(db, path)
        vandelay = next(
            c for c in db.list_companies(active_only=False) if c.name == "Vandelay Industries"
        )
        db.upsert_job(
            normalize_posting(
                RawPosting(
                    source_job_id="1",
                    title="Senior Backend Engineer",
                    location_raw="Remote - US",
                    employment_type_raw="Full-time",
                    description_html="<p>Build APIs.</p>",
                    description_text=None,
                    posting_url="https://vandelay.example/1",
                    apply_url=None,
                ),
                vandelay,
                settings,
            )
        )

        path.write_text(
            CSV_CONTENT.replace("greenhouse,vandelay", "ashby,vandelay-co"), encoding="utf-8"
        )
        _, total, _ = import_registry(db, path)

        assert total == 2
        moved = next(
            c for c in db.list_companies(active_only=False) if c.name == "Vandelay Industries"
        )
        assert (moved.id, moved.ats_type, moved.board_id) == (
            vandelay.id,
            AtsType.ASHBY,
            "vandelay-co",
        )
        assert db.count_jobs() == 1  # its history stays with it

    def test_a_company_with_two_boards_keeps_both_rows(self, tmp_path: Path, db: Database):
        path = tmp_path / "companies.csv"
        path.write_text(
            "name,ats_type,board_id\nVandelay Industries,greenhouse,vandelay\n", encoding="utf-8"
        )
        import_registry(db, path)

        path.write_text(
            "name,ats_type,board_id\n"
            "Vandelay Industries,greenhouse,vandelay\n"
            "Vandelay Industries,workday,vandelay/wd1/Vandelay\n",
            encoding="utf-8",
        )
        _, total, _ = import_registry(db, path)

        assert total == 2
        assert {c.ats_type for c in db.list_companies(active_only=False)} == {
            AtsType.GREENHOUSE,
            AtsType.WORKDAY,
        }

    def test_replace_deactivates_companies_not_in_new_file(self, tmp_path: Path, db: Database):
        old_path = tmp_path / "old.csv"
        old_path.write_text(CSV_CONTENT, encoding="utf-8")
        import_registry(db, old_path)

        new_path = tmp_path / "new.yaml"
        new_path.write_text(YAML_CONTENT, encoding="utf-8")
        processed, _total, deactivated = import_registry(db, new_path, replace=True)

        assert processed == 1
        assert deactivated == 2  # Vandelay Industries and Staffco, both absent from the new file
        active_names = {c.name for c in db.list_companies(active_only=True)}
        assert active_names == {"Widgets Inc"}
        assert len(db.list_companies(active_only=False)) == 3  # history preserved, not deleted

    def test_replace_keeps_company_present_in_both_files(self, tmp_path: Path, db: Database):
        old_path = tmp_path / "old.csv"
        old_path.write_text(CSV_CONTENT, encoding="utf-8")
        import_registry(db, old_path)

        # Re-import just Vandelay with replace=True: Staffco is deactivated, Vandelay stays active.
        new_path = tmp_path / "new.csv"
        new_path.write_text(
            "name,domain,ats_type,board_id,classification\n"
            "Vandelay Industries,vandelay.example,greenhouse,vandelay,product\n",
            encoding="utf-8",
        )
        _, _, deactivated = import_registry(db, new_path, replace=True)

        assert deactivated == 1
        active_boards = {c.board_id for c in db.list_companies(active_only=True)}
        assert active_boards == {"vandelay"}

    def test_delete_permanently_removes_companies_and_their_jobs(
        self, tmp_path: Path, db: Database, settings
    ):
        old_path = tmp_path / "old.csv"
        old_path.write_text(CSV_CONTENT, encoding="utf-8")
        import_registry(db, old_path)
        vandelay = next(c for c in db.list_companies(active_only=False) if c.board_id == "vandelay")

        raw = RawPosting(
            source_job_id="1",
            title="Senior Backend Engineer",
            location_raw="Remote - US",
            employment_type_raw="Full-time",
            description_html="<p>$180,000 - $220,000</p>",
            description_text=None,
            posting_url="https://vandelay.example/1",
            apply_url=None,
        )
        job = normalize_posting(raw, vandelay, settings)
        job_id, _, _ = db.upsert_job(job)
        assert db.count_jobs() == 1
        # Rows in other tables that point at the job have to go first.
        db.save_evaluation(make_evaluation(job_id))
        db.save_interest(make_interest(job_id))

        new_path = tmp_path / "new.yaml"
        new_path.write_text(YAML_CONTENT, encoding="utf-8")
        processed, total, removed = import_registry(db, new_path, delete=True)

        assert processed == 1
        assert removed == 2  # Vandelay Industries and Staffco
        assert total == 1
        assert db.count_jobs() == 0  # Vandelay's job history was removed along with the company
        assert {c.name for c in db.list_companies(active_only=False)} == {"Widgets Inc"}

    def test_unknown_ats_type_raises(self, tmp_path: Path):
        path = tmp_path / "bad.csv"
        path.write_text("name,ats_type,board_id\nBadCo,notanats,badco\n", encoding="utf-8")
        with pytest.raises(RegistryImportError):
            parse_registry_file(path)

    def test_recorded_unsupported_ats_types_do_not_raise(self, tmp_path: Path, db: Database):
        # These have no crawl adapter yet, but a registry curator should be able to record that a
        # company uses one (typically active=false) without the import failing — see AtsType's
        # docstring. (The supported ones are jobscan.adapters.ADAPTERS, exercised in test_adapters.)
        path = tmp_path / "unsupported.csv"
        path.write_text(
            "name,ats_type,board_id,active\n"
            "Taleo Co,taleo,taleoco,false\n"
            "Phenom Co,phenom,phenomco,false\n"
            "Eightfold Co,eightfold,eightfoldco,false\n"
            "SuccessFactors Co,successfactors,successfactorsco,false\n"
            "Custom Co,custom,customco,false\n",
            encoding="utf-8",
        )
        processed, total, _ = import_registry(db, path)
        assert processed == 5
        assert total == 5
        boards = {c.board_id: c for c in db.list_companies(active_only=False)}
        assert boards["taleoco"].ats_type == AtsType.TALEO
        assert boards["phenomco"].ats_type == AtsType.PHENOM
        assert boards["eightfoldco"].ats_type == AtsType.EIGHTFOLD
        assert boards["successfactorsco"].ats_type == AtsType.SUCCESSFACTORS

    def test_missing_required_field_raises(self, tmp_path: Path):
        path = tmp_path / "bad.csv"
        path.write_text("name,ats_type\nBadCo,greenhouse\n", encoding="utf-8")
        with pytest.raises(RegistryImportError):
            parse_registry_file(path)

    def test_blank_board_id_falls_back_to_domain(self, tmp_path: Path, db: Database):
        # "custom" (bespoke career-page) entries have no board-token API, so no real board_id —
        # domain is a stable, unique-per-company fallback rather than requiring one be invented.
        path = tmp_path / "custom.csv"
        path.write_text(
            "name,domain,ats_type,board_id,active\nWayne Enterprises,wayne.example,custom,,false\n",
            encoding="utf-8",
        )
        companies = parse_registry_file(path)
        assert companies[0].board_id == "wayne.example"

    def test_blank_board_id_without_domain_still_raises(self, tmp_path: Path):
        path = tmp_path / "bad.csv"
        path.write_text("name,ats_type,board_id,active\nBadCo,custom,,false\n", encoding="utf-8")
        with pytest.raises(RegistryImportError):
            parse_registry_file(path)
