"""The interest check: would the candidate want a role they could get? (jobscan.llm.interest)"""

from __future__ import annotations

import argparse
import dataclasses
import json

import pytest

from jobscan.cli import cmd_evaluate
from jobscan.config import Settings
from jobscan.db import Database
from jobscan.evaluate import evaluate_all
from jobscan.llm.batch import MessageBatcher
from jobscan.llm.client import AnthropicClient
from jobscan.llm.prompts import INTEREST_SYSTEM, load_profile, render_interests, render_profile_text
from jobscan.models import Interest
from jobscan.reports.csv_report import write_csv_report
from jobscan.reports.data import assemble_report_data
from jobscan.reports.json_report import build_json_report
from jobscan.reports.markdown_report import render_markdown
from tests.fakes import (
    EXAMPLE_PROFILE,
    VALID_EVALUATION,
    FakeBatchSdk,
    FakeSdkClient,
    json_response,
    make_evaluation,
    make_interest,
    refusal_response,
    seed_company,
    seed_job,
)

INTERESTS = """
work_interests:
  love:
    - Maps and transport networks
  never:
    - Gambling
"""


def interest_response(level: str = "love", **tokens):
    return json_response(
        {"subject": "Route planning for ferries.", "reason": "You love maps.", "interest": level},
        **tokens,
    )


def client_for(sdk) -> AnthropicClient:
    return AnthropicClient(api_key=None, model="test-model", client=sdk)


def write_profile(settings: Settings, interests: str) -> None:
    settings.profile_path.write_text(
        EXAMPLE_PROFILE.read_text(encoding="utf-8") + interests, encoding="utf-8"
    )


@pytest.fixture()
def settings(settings: Settings, tmp_path) -> Settings:
    """The usual test settings, with a profile that has a ``work_interests`` section."""
    settings = dataclasses.replace(settings, profile_path=tmp_path / "profile.yaml")
    write_profile(settings, INTERESTS)
    return settings


class TestProfileSection:
    def test_interests_never_reach_the_fit_evaluation(self, settings):
        profile = load_profile(settings.profile_path)
        assert render_profile_text(profile) == render_profile_text(load_profile(EXAMPLE_PROFILE))

    def test_levels_are_listed_from_love_to_never(self, settings):
        assert render_interests(load_profile(settings.profile_path)) == (
            "Love:\n- Maps and transport networks\n\nNever:\n- Gambling"
        )

    def test_a_profile_without_the_section_has_none(self):
        assert render_interests(load_profile(EXAMPLE_PROFILE)) == ""


class TestInterestCheck:
    def test_a_shortlisted_role_is_judged_once(self, db: Database, settings):
        job = seed_job(db, settings, seed_company(db))
        sdk = FakeSdkClient([json_response(VALID_EVALUATION), interest_response()])

        first = evaluate_all(db, settings, client=client_for(sdk))
        second = evaluate_all(db, settings, client=client_for(sdk))

        assert (first.interests_judged, second.interests_judged) == (1, 0)
        judgment = db.get_interest(job.id)
        assert (judgment.interest, judgment.subject) == (
            Interest.LOVE,
            "Route planning for ferries.",
        )
        evaluation_call, interest_call = sdk.messages.calls
        assert "transport networks" not in json.dumps(evaluation_call["messages"])
        assert "transport networks" in json.dumps(interest_call["messages"])
        assert interest_call["system"][0]["text"] == INTEREST_SYSTEM

    def test_its_tokens_count_toward_the_run(self, db: Database, settings):
        seed_job(db, settings, seed_company(db))
        sdk = FakeSdkClient(
            [
                json_response(VALID_EVALUATION, input_tokens=100, output_tokens=50),
                interest_response(input_tokens=30, output_tokens=7),
            ]
        )

        stats = evaluate_all(db, settings, client=client_for(sdk))

        assert (stats.input_tokens, stats.output_tokens) == (130, 57)

    def test_editing_the_interests_judges_only_the_interest_again(self, db: Database, settings):
        job = seed_job(db, settings, seed_company(db))
        sdk = FakeSdkClient(
            [json_response(VALID_EVALUATION), interest_response(), interest_response("never")]
        )
        evaluate_all(db, settings, client=client_for(sdk))

        write_profile(settings, INTERESTS.replace("Gambling", "Ferries"))
        stats = evaluate_all(db, settings, client=client_for(sdk), refresh_stale=True)

        assert (stats.sent_to_llm, stats.interests_judged) == (0, 1)
        assert db.get_interest(job.id).interest == Interest.NEVER

    def test_a_rejected_role_is_not_judged(self, db: Database, settings):
        job = seed_job(db, settings, seed_company(db))
        reject = dict(VALID_EVALUATION, verdict="reject", primary_rejection_reason="Needs Rust.")

        evaluate_all(db, settings, client=client_for(FakeSdkClient([json_response(reject)])))

        assert db.get_interest(job.id) is None

    def test_a_failed_check_keeps_the_role_and_is_tried_again(self, db: Database, settings):
        job = seed_job(db, settings, seed_company(db))
        sdk = FakeSdkClient(
            [json_response(VALID_EVALUATION), refusal_response(), interest_response()]
        )

        evaluate_all(db, settings, client=client_for(sdk))
        assert [row.job.id for row in assemble_report_data(db, settings).apply_next] == [job.id]
        assert db.get_interest(job.id) is None

        evaluate_all(db, settings, client=client_for(sdk))
        assert db.get_interest(job.id).interest == Interest.LOVE

    def test_a_limit_covers_interest_checks_too(self, db: Database, settings):
        company = seed_company(db)
        for number in (1, 2):
            seed_job(
                db,
                settings,
                company,
                str(number),
                description=f"We build product {number}. $180,000 - $220,000 per year.",
            )
        sdk = FakeSdkClient(
            [json_response(VALID_EVALUATION), json_response(VALID_EVALUATION), interest_response()]
        )

        stats = evaluate_all(db, settings, client=client_for(sdk), limit=3)

        assert (stats.sent_to_llm, stats.interests_judged) == (2, 1)

    def test_batched_it_is_the_last_round(self, db: Database, settings):
        job = seed_job(db, settings, seed_company(db))
        sdk = FakeBatchSdk(
            lambda params: (
                interest_response()
                if "transport networks" in json.dumps(params["messages"])
                else json_response(VALID_EVALUATION)
            )
        )

        evaluate_all(
            db,
            settings,
            client=client_for(object()),
            batch=True,
            batcher=MessageBatcher(sdk=sdk, poll_seconds=0),
        )

        assert [len(batch) for batch in sdk.sent] == [1, 1]
        assert db.get_interest(job.id).interest == Interest.LOVE

    def test_a_dry_run_counts_the_checks_and_makes_none(self, db: Database, settings, capsys):
        job = seed_job(db, settings, seed_company(db))
        db.save_evaluation(make_evaluation(job.id, description_hash=job.description_hash))

        cmd_evaluate(
            argparse.Namespace(limit=None, refresh_stale=False, batch=False, dry_run=True), settings
        )

        assert "Interest checks: 1 shortlisted roles" in capsys.readouterr().out
        assert db.get_interest(job.id) is None


class TestApplyNext:
    def _seed(self, db: Database, settings, levels: dict[str, Interest | None]) -> None:
        """One Best Bet per company, each judged at the level given (None: not judged)."""
        for name, level in levels.items():
            company = seed_company(db, name)
            job = seed_job(db, settings, company, company.board_id)
            db.save_evaluation(make_evaluation(job.id))
            if level is not None:
                db.save_interest(make_interest(job.id, level))

    def test_the_most_wanted_come_first_and_the_unwanted_stay_out(self, db: Database, settings):
        self._seed(
            db,
            settings,
            {
                "Vandelay Industries": Interest.DISLIKE,
                "Stark Industries": Interest.PASSABLE,
                "Tyrell Corporation": Interest.NEVER,
                "Cyberdyne Systems": Interest.LIKE,
                "Nakatomi Trading": Interest.LOVE,
            },
        )

        data = assemble_report_data(db, settings)

        assert [row.company.name for row in data.apply_next] == [
            "Nakatomi Trading",
            "Cyberdyne Systems",
            "Stark Industries",
        ]
        assert len(data.best_bets) == 5  # tastes never cost a role its place in its tier

    def test_an_unjudged_role_counts_as_an_ordinary_one(self, db: Database, settings):
        self._seed(
            db,
            settings,
            {
                "Vandelay Industries": None,
                "Stark Industries": Interest.LIKE,
                "Tyrell Corporation": Interest.DISLIKE,
            },
        )

        data = assemble_report_data(db, settings)

        assert [row.company.name for row in data.apply_next] == [
            "Stark Industries",
            "Vandelay Industries",
        ]
        assert "| not judged |" in render_markdown(data)

    def test_the_reports_show_the_judgment(self, db: Database, settings, tmp_path):
        self._seed(db, settings, {"Nakatomi Trading": Interest.LOVE})
        data = assemble_report_data(db, settings)

        queue, _, rest = render_markdown(data).partition("## Run statistics")
        assert "| love | $180,000 - $220,000 / year |" in queue
        assert "- Interest: **love** — Route planning for ferries. You love maps." in rest
        assert build_json_report(data)["best_bets"][0]["interest"]["level"] == "love"
        write_csv_report(data, tmp_path / "report.csv")
        header, line = (tmp_path / "report.csv").read_text(encoding="utf-8").splitlines()[:2]
        assert line.split(",")[header.split(",").index("interest")] == "love"
