from __future__ import annotations

import dataclasses
import json
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import ClassVar

import httpx
import pytest
import respx

from jobscan.config import ModelPricing
from jobscan.db import Database
from jobscan.evaluate import evaluate_all
from jobscan.filters import FilterReason
from jobscan.llm import prompts
from jobscan.llm.batch import MessageBatcher
from jobscan.llm.client import AnthropicClient
from jobscan.llm.prompts import (
    evaluation_rubric_version,
    render_profile_text,
    triage_rubric_version,
)
from jobscan.models import CompanyClassification, EvaluateStats, ManualOverride, ScopeFit, Verdict
from jobscan.normalize import compute_details_hash
from jobscan.profile import load_profile
from tests.fakes import (
    VALID_EVALUATION,
    FakeBatchSdk,
    FakeSdkClient,
    json_response,
    make_evaluation,
    refusal_response,
    seed_company,
    seed_job,
)


def triage_response(
    skip_full_evaluation: bool,
    reason="test reason",
    input_tokens=30,
    output_tokens=10,
    disqualifier=None,
    quote=None,
):
    """A skip defaults to one the substantiation check accepts: an allowed category, quoting words
    that really are in seed_job's default description."""
    if disqualifier is None:
        disqualifier = "excluded_industry" if skip_full_evaluation else "none"
    if quote is None:
        quote = "We build our own SaaS product." if skip_full_evaluation else ""
    return json_response(
        {
            "disqualifier_quote": quote,
            "quote_is_hard_requirement": skip_full_evaluation,
            "disqualifier": disqualifier,
            "skip_full_evaluation": skip_full_evaluation,
            "reason": reason,
        },
        input_tokens,
        output_tokens,
    )


class ConcurrentSdk:
    """Answers any call with a valid evaluation, from any thread; with a barrier, a call waits until
    that many are in flight at once — so a test passes only if calls really overlap."""

    def __init__(self, barrier: threading.Barrier | None = None, fail: bool = False):
        self.calls = 0
        self._lock = threading.Lock()
        self._barrier = barrier
        self._fail = fail
        self.messages = self

    def create(self, **kwargs):
        with self._lock:
            self.calls += 1
        if self._barrier is not None:
            self._barrier.wait(timeout=10)
        return refusal_response() if self._fail else json_response(VALID_EVALUATION)


class TestParallelEvaluation:
    def _seed(self, db, settings, descriptions):
        company = seed_company(db)
        return [
            seed_job(
                db,
                settings,
                company,
                source_job_id=str(i),
                description=f"{text} $180,000 - $220,000 per year.",
            )
            for i, text in enumerate(descriptions)
        ]

    def test_llm_calls_overlap_and_every_verdict_is_saved(self, db: Database, settings):
        jobs = self._seed(db, settings, [f"We build product {i}." for i in range(6)])
        sdk = ConcurrentSdk(barrier=threading.Barrier(3))

        stats = evaluate_all(
            db,
            dataclasses.replace(settings, evaluate_workers=3),
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
        )

        assert sdk.calls == 6 and stats.sent_to_llm == 6
        assert all(db.get_evaluation_for_job(job.id) is not None for job in jobs)

    def test_postings_sharing_a_description_still_cost_one_call(self, db: Database, settings):
        jobs = self._seed(
            db, settings, ["We build product A.", "We build product A.", "We build product B."]
        )
        sdk = ConcurrentSdk()

        stats = evaluate_all(
            db,
            dataclasses.replace(settings, evaluate_workers=3),
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
        )

        assert sdk.calls == 2
        assert (stats.sent_to_llm, stats.cache_hits) == (2, 1)
        assert all(db.get_evaluation_for_job(job.id) is not None for job in jobs)

    def test_a_failed_call_leaves_its_followers_awaiting_too(self, db: Database, settings):
        self._seed(db, settings, ["We build product A.", "We build product A."])

        stats = evaluate_all(
            db,
            dataclasses.replace(settings, evaluate_workers=2),
            client=AnthropicClient(
                api_key=None, model="test-model", client=ConcurrentSdk(fail=True)
            ),
        )

        assert (stats.llm_errors, stats.unverified, stats.sent_to_llm) == (1, 2, 0)

    def test_a_limit_runs_one_at_a_time_and_is_exact(self, db: Database, settings):
        self._seed(db, settings, [f"We build product {i}." for i in range(5)])
        sdk = ConcurrentSdk()

        stats = evaluate_all(
            db,
            dataclasses.replace(settings, evaluate_workers=4),
            limit=2,
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
        )

        assert sdk.calls == 2 and stats.sent_to_llm == 2

    def test_a_dry_run_makes_no_calls_and_logs_no_run(self, db: Database, settings):
        self._seed(db, settings, ["We build product A.", "We build product B."])
        sdk = ConcurrentSdk()

        stats = evaluate_all(
            db,
            dataclasses.replace(settings, anthropic_api_key="sk-test", triage_model="t"),
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
            dry_run=True,
        )

        assert sdk.calls == 0
        assert stats.unverified == 2
        assert db.latest_evaluation_run() is None


class TestBatchedEvaluation:
    """`--batch`: the same calls, sent through the Message Batches API one round at a time."""

    NEAR_MISS: ClassVar[dict] = {
        **VALID_EVALUATION,
        "verdict": "borderline",
        "scope_fit": "one_step_up",
        "worth_applying": False,
    }

    def test_each_round_of_calls_goes_out_as_one_batch(self, db: Database, settings):
        company = seed_company(db)
        # seed_job's default description holds the quote a substantiated triage skip needs.
        skipped = seed_job(db, settings, company, source_job_id="1")
        matched = seed_job(
            db,
            settings,
            company,
            "2",
            description="We build product Match. $180,000 - $220,000 per year.",
        )
        near = seed_job(
            db,
            settings,
            company,
            "3",
            description="We build product Near. $180,000 - $220,000 per year.",
        )
        near_looks = []

        def respond(params):
            text = json.dumps(params["messages"])
            if params["model"] == "test-haiku-model":
                return triage_response(skip_full_evaluation="our own SaaS product" in text)
            if "product Near" in text:
                near_looks.append(1)
                worth = len(near_looks) > 1
                return json_response({**self.NEAR_MISS, "worth_applying": worth})
            return json_response(VALID_EVALUATION)

        sdk = FakeBatchSdk(respond)
        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=object()),
            triage_client=AnthropicClient(api_key=None, model="test-haiku-model", client=object()),
            batch=True,
            batcher=MessageBatcher(sdk=sdk, poll_seconds=0),
        )

        # Triage for all three, full evaluations for the two it passed, one second look.
        assert [len(batch) for batch in sdk.sent] == [3, 2, 1]
        assert (stats.triage_skipped, stats.sent_to_llm, stats.second_looks_kept) == (1, 2, 1)
        assert db.get_evaluation_for_job(skipped.id).model_name == "triage:test-haiku-model"
        assert db.get_evaluation_for_job(matched.id).verdict == Verdict.STRONG_MATCH
        assert db.get_evaluation_for_job(near.id).worth_applying is True
        assert stats.batched and db.latest_evaluation_run().batched

    @respx.mock
    def test_a_company_classification_is_a_round_of_its_own(self, db: Database, settings):
        respx.get("https://vandelay.example/").mock(
            return_value=httpx.Response(200, text="<main>We build software.</main>")
        )
        company = seed_company(db, classification=CompanyClassification.UNKNOWN)
        job = seed_job(db, settings, company)

        def respond(params):
            if "classification" in params["output_config"]["format"]["schema"]["properties"]:
                return json_response(
                    {"classification": "product", "confidence": 0.9, "evidence": "Sells software."}
                )
            return json_response(VALID_EVALUATION)

        sdk = FakeBatchSdk(respond)
        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=object()),
            batch=True,
            batcher=MessageBatcher(sdk=sdk, poll_seconds=0),
        )

        assert [len(batch) for batch in sdk.sent] == [1, 1]
        assert (stats.companies_classified, stats.sent_to_llm) == (1, 1)
        assert db.get_evaluation_for_job(job.id) is not None

    def test_a_failed_batch_leaves_postings_awaiting_evaluation(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company)

        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=object()),
            batch=True,
            batcher=MessageBatcher(sdk=FakeBatchSdk(None, fail_create=True), poll_seconds=0),
        )

        assert (stats.llm_errors, stats.unverified) == (1, 1)
        assert db.get_evaluation_for_job(job.id) is None

    def test_a_batched_run_cannot_take_a_limit(self, db: Database, settings):
        with pytest.raises(ValueError, match="limit"):
            evaluate_all(db, settings, batch=True, limit=3)


class TestEvaluateAll:
    def test_factual_rejection_skips_llm(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company, description="No salary mentioned here at all.")
        client = AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([]))

        stats = evaluate_all(db, settings, client=client)

        assert stats.factual_rejected == 1
        assert stats.sent_to_llm == 0

    def test_llm_evaluation_happy_path(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(VALID_EVALUATION)]),
        )

        stats = evaluate_all(db, settings, client=client)

        assert stats.sent_to_llm == 1
        assert stats.verdict_counts["strong_match"] == 1

    NEAR_MISS: ClassVar[dict] = {
        **VALID_EVALUATION,
        "verdict": "borderline",
        "scope_fit": "one_step_up",
        "worth_applying": False,
        "primary_rejection_reason": "Go and React day to day",
    }

    def test_near_miss_gets_a_second_look_and_keeps_the_more_favourable(
        self, db: Database, settings
    ):
        # The same posting came back not-worth-applying twice and worth-applying once in three
        # live runs; one unlucky sample shouldn't decide it.
        company = seed_company(db)
        job = seed_job(db, settings, company)
        second = {**self.NEAR_MISS, "worth_applying": True}
        sdk = FakeSdkClient([json_response(self.NEAR_MISS), json_response(second)])
        client = AnthropicClient(api_key=None, model="test-model", client=sdk)

        stats = evaluate_all(db, settings, client=client)

        assert sdk.messages.call_count == 2
        assert (stats.second_looks, stats.second_looks_kept) == (1, 1)
        assert stats.input_tokens == 200  # both calls are paid for
        assert db.get_evaluation_for_job(job.id).worth_applying is True

    def test_a_less_favourable_second_look_is_discarded(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        worse = {**self.NEAR_MISS, "verdict": "reject"}
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(self.NEAR_MISS), json_response(worse)]),
        )

        stats = evaluate_all(db, settings, client=client)

        assert (stats.second_looks, stats.second_looks_kept) == (1, 0)
        assert db.get_evaluation_for_job(job.id).verdict == Verdict.BORDERLINE

    def test_a_clear_reject_gets_no_second_look(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)
        reject = {**self.NEAR_MISS, "verdict": "reject"}
        sdk = FakeSdkClient([json_response(reject)])

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 1
        assert stats.second_looks == 0

    # A strong match the frontend gate alone takes off the shortlist. Measured: re-running shortlisted
    # postings, the gate flipped on runs of three postings, rejecting them.
    FRONTEND_GATED: ClassVar[dict] = {**VALID_EVALUATION, "frontend_fit": "too_heavy"}

    @pytest.mark.parametrize(
        "gated",
        [
            {"frontend_fit": "too_heavy"},
            {"working_hours_fit": "conflicts", "working_hours_quote": "Eastern Time hours"},
        ],
    )
    def test_an_attractive_verdict_rejected_only_by_a_gate_gets_a_second_look(
        self, db: Database, settings, gated
    ):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        sdk = FakeSdkClient(
            [json_response({**VALID_EVALUATION, **gated}), json_response(VALID_EVALUATION)]
        )

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 2
        assert (stats.second_looks, stats.second_looks_kept) == (1, 1)
        kept = db.get_evaluation_for_job(job.id)
        assert kept.frontend_fit.value == kept.working_hours_fit.value == "compatible"

    def test_a_second_look_the_gate_also_rejects_keeps_the_first(self, db: Database, settings):
        # The second is rejected by the gate too, so a higher coverage doesn't make it better.
        company = seed_company(db)
        job = seed_job(db, settings, company)
        sdk = FakeSdkClient(
            [
                json_response(self.FRONTEND_GATED),
                json_response(
                    {**self.FRONTEND_GATED, "verdict": "borderline", "worth_applying": False}
                ),
            ]
        )

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert (stats.second_looks, stats.second_looks_kept) == (1, 0)
        assert db.get_evaluation_for_job(job.id).verdict == Verdict.STRONG_MATCH

    def test_a_gated_reject_gets_no_second_look(self, db: Database, settings):
        # Without the gate it would still be rejected: nothing for a second look to rescue.
        company = seed_company(db)
        seed_job(db, settings, company)
        sdk = FakeSdkClient([json_response({**self.FRONTEND_GATED, "verdict": "reject"})])

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 1
        assert stats.second_looks == 0

    def test_a_failed_second_look_keeps_the_first_evaluation(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        sdk = FakeSdkClient([json_response(self.NEAR_MISS), refusal_response()])

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 2
        assert (stats.second_looks, stats.llm_errors, stats.sent_to_llm) == (0, 0, 1)
        assert db.get_evaluation_for_job(job.id).verdict == Verdict.BORDERLINE

    def test_second_run_uses_cache_not_new_llm_call(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)
        sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        client = AnthropicClient(api_key=None, model="test-model", client=sdk)

        evaluate_all(db, settings, client=client)
        stats2 = evaluate_all(db, settings, client=client)

        assert sdk.messages.call_count == 1
        assert stats2.cache_hits == 1
        assert stats2.sent_to_llm == 0

    def test_duplicate_description_across_jobs_reuses_cache(self, db: Database, settings):
        company = seed_company(db)
        same_description = "We build our own SaaS product. $180,000 - $220,000 per year."
        seed_job(db, settings, company, source_job_id="1", description=same_description)
        seed_job(db, settings, company, source_job_id="2", description=same_description)

        sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        client = AnthropicClient(api_key=None, model="test-model", client=sdk)

        stats = evaluate_all(db, settings, client=client)

        assert sdk.messages.call_count == 1
        assert stats.sent_to_llm == 1
        assert stats.cache_hits == 1

    @pytest.mark.parametrize(
        "other", [{"location": "New York, NY (Remote)"}, {"title": "Senior Backend Engineer II"}]
    )
    def test_same_description_with_other_details_is_judged_on_its_own(
        self, db: Database, settings, other
    ):
        # An employer posted one Senior Backend Engineer text in New York, San Francisco and "United
        # States - Remote"; the remote copy carried the New York copy's hybrid rejection.
        company = seed_company(db)
        same_description = "We build our own SaaS product. $180,000 - $220,000 per year."
        seed_job(db, settings, company, source_job_id="1", description=same_description)
        seed_job(db, settings, company, source_job_id="2", description=same_description, **other)

        sdk = FakeSdkClient([json_response(VALID_EVALUATION), json_response(VALID_EVALUATION)])
        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 2
        assert (stats.sent_to_llm, stats.cache_hits) == (2, 0)

    def test_a_verdict_from_before_details_were_recorded_counts_for_the_posting_it_was_judged_on(
        self, db: Database, settings
    ):
        company = seed_company(db)
        same_description = "We build our own SaaS product. $180,000 - $220,000 per year."
        judged = seed_job(db, settings, company, source_job_id="1", description=same_description)
        elsewhere = seed_job(
            db,
            settings,
            company,
            source_job_id="2",
            description=same_description,
            location="New York, NY (Remote)",
        )
        original = make_evaluation(judged.id, description_hash=judged.description_hash)
        db.save_evaluation(original)
        db.save_evaluation(
            dataclasses.replace(original, job_id=elsewhere.id)
        )  # an old cache-hit copy
        db.conn.execute("UPDATE evaluations SET details_hash = NULL")

        db._backfill_details_hash()
        sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 1  # only the copy in New York is judged again
        assert (stats.sent_to_llm, stats.cache_hits) == (1, 1)
        assert db.get_evaluation_for_job(elsewhere.id).details_hash == compute_details_hash(
            elsewhere
        )

    def test_no_api_key_marks_unverified_not_rejected(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)
        assert settings.anthropic_api_key is None

        stats = evaluate_all(db, settings)

        assert stats.unverified == 1
        assert stats.factual_rejected == 0

    def test_job_level_manual_override_skips_llm(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, description="No salary published here.")
        db.set_manual_override(
            ManualOverride(
                "job", job.id, "verdict", "strong_match", "I know this role", datetime.now(UTC)
            )
        )
        client = AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([]))

        stats = evaluate_all(db, settings, client=client)

        assert stats.manual_overrides_applied == 1
        assert stats.factual_rejected == 0
        evaluation = db.get_evaluation_for_job(job.id)
        assert evaluation.verdict == Verdict.STRONG_MATCH

    def test_a_manual_override_is_saved_once_not_every_run(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        db.set_manual_override(
            ManualOverride(
                "job", job.id, "verdict", "strong_match", "I know this role", datetime.now(UTC)
            )
        )
        for _ in range(3):
            evaluate_all(
                db,
                settings,
                client=AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([])),
            )

        assert (
            db.conn.execute(
                "SELECT COUNT(*) FROM evaluations WHERE job_id = ?", (job.id,)
            ).fetchone()[0]
            == 1
        )

    def test_postings_sharing_a_description_do_not_grow_the_history_every_run(
        self, db: Database, settings
    ):
        company = seed_company(db)
        same_description = "We build our own SaaS product. $180,000 - $220,000 per year."
        seed_job(db, settings, company, source_job_id="1", description=same_description)
        seed_job(db, settings, company, source_job_id="2", description=same_description)
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(VALID_EVALUATION)]),
        )

        for _ in range(3):
            evaluate_all(db, settings, client=client)

        assert db.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 2

    def test_company_classification_override_rejects_without_llm_classification_call(
        self, db: Database, settings
    ):
        company = seed_company(db, classification=CompanyClassification.UNKNOWN)
        seed_job(db, settings, company)
        db.set_manual_override(
            ManualOverride(
                "company",
                company.id,
                "classification",
                "consulting",
                "known staffing shop",
                datetime.now(UTC),
            )
        )
        client = AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([]))

        stats = evaluate_all(db, settings, client=client)

        assert stats.factual_rejected == 1
        assert stats.companies_classified == 0

    def test_run_stats_are_persisted_and_recoverable(self, db: Database, settings):
        # A standalone `report` invocation (run separately from `evaluate`) needs to recover the
        # most recent run's stats from the database rather than showing nothing.
        company = seed_company(db)
        seed_job(db, settings, company)
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(VALID_EVALUATION)]),
        )

        stats = evaluate_all(db, settings, client=client)

        recovered = db.latest_evaluation_run()
        assert recovered is not None
        assert recovered.sent_to_llm == stats.sent_to_llm == 1
        assert recovered.jobs_considered == stats.jobs_considered
        assert recovered.verdict_counts == stats.verdict_counts
        assert recovered.input_tokens == stats.input_tokens
        assert recovered.finished_at is not None

    def test_this_runs_work_is_counted_apart_from_the_pool(self, db: Database, settings):
        # Observed: a run with no new postings reported "1744 factually rejected" — the whole pool.
        company = seed_company(db)
        seed_job(db, settings, company, source_job_id="1")
        seed_job(
            db, settings, company, source_job_id="2", description="No salary mentioned here at all."
        )
        sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        client = AnthropicClient(api_key=None, model="test-model", client=sdk)

        first = evaluate_all(db, settings, client=client)
        second = evaluate_all(db, settings, client=client)

        assert (first.newly_filtered, first.new_verdict_counts) == (1, {"strong_match": 1})
        assert (second.newly_filtered, second.new_verdict_counts) == (0, {})
        # The pool-wide counts are the same both runs.
        assert (second.factual_rejected, second.verdict_counts) == (1, {"strong_match": 1})
        recovered = db.latest_evaluation_run()
        assert (recovered.newly_filtered, recovered.new_verdict_counts) == (0, {})

    def test_a_deactivated_companys_postings_leave_the_pool(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)
        db.conn.execute("UPDATE companies SET active = 0 WHERE id = ?", (company.id,))
        sdk = FakeSdkClient([])

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert stats.jobs_considered == 0
        assert sdk.messages.call_count == 0

    def test_limit_caps_real_llm_calls_not_free_work(self, db: Database, settings):
        company = seed_company(db)
        for i in range(3):
            seed_job(
                db,
                settings,
                company,
                source_job_id=str(i),
                title=f"Senior Backend Engineer {i}",
                description=f"We build our own SaaS product, role variant {i}. $180,000 - $220,000 per year.",
            )
        sdk = FakeSdkClient([json_response(VALID_EVALUATION), json_response(VALID_EVALUATION)])
        client = AnthropicClient(api_key=None, model="test-model", client=sdk)

        stats = evaluate_all(db, settings, client=client, limit=2)

        assert stats.sent_to_llm == 2
        assert sdk.messages.call_count == 2


class TestCompanyClassification:
    """An unclassified employer is classified once by the LLM, and a consulting answer rejects its
    postings before any job evaluation — the one LLM answer that is final."""

    @respx.mock
    def test_a_company_classified_as_consulting_has_its_postings_rejected(
        self, db: Database, settings
    ):
        respx.get("https://vandelay.example/").mock(
            return_value=httpx.Response(200, text="<main>We staff your teams.</main>")
        )
        company = seed_company(db, classification=CompanyClassification.UNKNOWN)
        job = seed_job(db, settings, company)
        sdk = FakeSdkClient(
            [
                json_response(
                    {
                        "classification": "consulting",
                        "confidence": 0.9,
                        "evidence": "A staffing firm.",
                    }
                )
            ]
        )

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert (stats.companies_classified, stats.factual_rejected, stats.sent_to_llm) == (1, 1, 0)
        assert db.get_company(company.id).classification == CompanyClassification.CONSULTING
        assert db.has_filter_log(job.id, FilterReason.CONSULTING_EMPLOYER)

    @respx.mock
    def test_a_failed_classification_never_rejects(self, db: Database, settings):
        # Neither an unreachable homepage nor an unusable answer is evidence of a staffing firm: the
        # posting goes on to its evaluation and the company stays unclassified.
        respx.get("https://vandelay.example/").mock(return_value=httpx.Response(404))
        company = seed_company(db, classification=CompanyClassification.UNKNOWN)
        seed_job(db, settings, company)
        sdk = FakeSdkClient(
            [
                json_response(
                    {"classification": "nonprofit", "confidence": 0.5, "evidence": "unclear"}
                ),
                json_response(VALID_EVALUATION),
            ]
        )

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert (stats.companies_classified, stats.factual_rejected, stats.sent_to_llm) == (0, 0, 1)
        assert db.get_company(company.id).classification == CompanyClassification.UNKNOWN


class TestEstimatedCost:
    def test_applies_cache_write_and_read_multipliers(self, settings):
        # $3/MTok input, $15/MTok output (from the settings fixture). Cache writes cost 1.25x
        # base input, cache reads 0.1x — Anthropic's standard ephemeral-cache multipliers.
        stats = EvaluateStats(
            input_tokens=1000,
            cache_creation_input_tokens=1000,
            cache_read_input_tokens=1000,
            output_tokens=1000,
        )
        cost = stats.estimated_cost_usd(settings)
        expected = (
            1000 * 3.0 + 1000 * 3.0 * 1.25 + 1000 * 3.0 * 0.1
        ) / 1_000_000 + 1000 * 15.0 / 1_000_000
        assert cost == pytest.approx(expected)

    def test_zero_cache_tokens_matches_plain_input_output_cost(self, settings):
        stats = EvaluateStats(input_tokens=2000, output_tokens=500)
        cost = stats.estimated_cost_usd(settings)
        assert cost == pytest.approx(2000 * 3.0 / 1_000_000 + 500 * 15.0 / 1_000_000)

    def test_cache_reads_are_priced_at_the_models_own_rate(self, settings):
        # Sonnet and Opus from 5.5 on charge 0.05x for a cache read, not the usual 0.1x.
        stats = EvaluateStats(cache_read_input_tokens=1_000_000)
        priced = dataclasses.replace(
            settings,
            anthropic_pricing={
                "claude-sonnet-5": ModelPricing(3.0, 15.0, cache_read_multiplier=0.05)
            },
        )
        assert stats.estimated_cost_usd(priced) == pytest.approx(3.0 * 0.05)

    def test_a_batched_run_costs_half_of_every_kind_of_token(self, settings):
        tokens = {
            "input_tokens": 1000,
            "output_tokens": 1000,
            "cache_creation_input_tokens": 1000,
            "cache_read_input_tokens": 1000,
            "triage_input_tokens": 1000,
            "triage_output_tokens": 1000,
            "triage_model": "claude-haiku-test",
        }
        direct = EvaluateStats(**tokens).estimated_cost_usd(settings)
        batched = EvaluateStats(**tokens, batched=True).estimated_cost_usd(settings)
        assert batched == pytest.approx(direct / 2)

    def test_unrecognized_model_returns_none(self, settings):
        stats = EvaluateStats(input_tokens=1000, output_tokens=100)
        unpriced_settings = dataclasses.replace(settings, anthropic_model="some-unpriced-model")
        assert stats.estimated_cost_usd(unpriced_settings) is None

    def test_triage_tokens_priced_at_the_triage_models_own_rate(self, settings):
        # Triage typically runs a cheaper model than the main evaluation ($0.8/$4 vs $3/$15 in
        # this fixture) — its tokens must use ITS pricing, not the main model's, or a run using
        # both would silently misreport cost.
        stats = EvaluateStats(
            input_tokens=1000,
            output_tokens=200,
            triage_input_tokens=5000,
            triage_output_tokens=500,
            triage_model="claude-haiku-test",
        )
        cost = stats.estimated_cost_usd(settings)
        expected = (1000 * 3.0 + 200 * 15.0) / 1_000_000 + (5000 * 0.8 + 500 * 4.0) / 1_000_000
        assert cost == pytest.approx(expected)

    def test_unpriced_triage_model_is_silently_excluded_not_fatal(self, settings):
        # The main run's cost estimate shouldn't disappear just because the triage model has no
        # pricing entry — that would make estimated_cost_usd return None for the whole run over a
        # config gap in a secondary, optional feature.
        stats = EvaluateStats(
            input_tokens=1000,
            output_tokens=200,
            triage_input_tokens=5000,
            triage_output_tokens=500,
            triage_model="some-unpriced-triage-model",
        )
        cost = stats.estimated_cost_usd(settings)
        assert cost == pytest.approx((1000 * 3.0 + 200 * 15.0) / 1_000_000)


class TestTriageIntegration:
    def test_skip_avoids_the_full_evaluation_call(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)

        full_eval_sdk = FakeSdkClient([])  # no responses queued — an unexpected call raises
        full_eval_client = AnthropicClient(api_key=None, model="test-model", client=full_eval_sdk)
        triage_sdk = FakeSdkClient(
            [triage_response(skip_full_evaluation=True, reason="Requires 8+ years Rust.")]
        )
        triage_client = AnthropicClient(api_key=None, model="test-haiku-model", client=triage_sdk)

        stats = evaluate_all(db, settings, client=full_eval_client, triage_client=triage_client)

        assert full_eval_sdk.messages.call_count == 0
        assert stats.triaged == 1
        assert stats.triage_skipped == 1
        assert stats.sent_to_llm == 0
        assert stats.verdict_counts == {"reject": 1}

        saved = db.get_evaluation_by_hash(db.get_active_jobs()[0].description_hash)
        assert saved.worth_applying is False
        assert saved.verdict == Verdict.REJECT
        assert saved.primary_rejection_reason == "Requires 8+ years Rust."
        assert saved.model_name == "triage:test-haiku-model"
        assert saved.evidence == ['excluded_industry: "We build our own SaaS product."']

    def test_skip_the_posting_does_not_support_goes_to_the_full_evaluation(
        self, db: Database, settings
    ):
        # Observed live: Haiku skipped a Software Engineer II as "overqualified" despite being told
        # level is not a skip reason. A skip now needs an allowed category and a real quote.
        company = seed_company(db)
        seed_job(db, settings, company)
        full_eval_sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        triage_sdk = FakeSdkClient(
            [
                triage_response(
                    skip_full_evaluation=True,
                    disqualifier="required_specialty",
                    quote="would be overqualified",
                )
            ]
        )

        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=full_eval_sdk),
            triage_client=AnthropicClient(
                api_key=None, model="test-haiku-model", client=triage_sdk
            ),
        )

        assert full_eval_sdk.messages.call_count == 1
        assert (stats.triage_overruled, stats.triage_skipped, stats.sent_to_llm) == (1, 0, 1)

    def test_triage_screen_out_is_marked_not_assessed(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        triage_client = AnthropicClient(
            api_key=None,
            model="test-haiku-model",
            client=FakeSdkClient([triage_response(skip_full_evaluation=True)]),
        )

        evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([])),
            triage_client=triage_client,
        )

        assert db.get_evaluation_for_job(job.id).scope_fit == ScopeFit.NOT_ASSESSED

    def test_no_skip_proceeds_to_the_full_evaluation(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)

        full_eval_sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        full_eval_client = AnthropicClient(api_key=None, model="test-model", client=full_eval_sdk)
        triage_sdk = FakeSdkClient(
            [triage_response(skip_full_evaluation=False, reason="Real overlap.")]
        )
        triage_client = AnthropicClient(api_key=None, model="test-haiku-model", client=triage_sdk)

        stats = evaluate_all(db, settings, client=full_eval_client, triage_client=triage_client)

        assert full_eval_sdk.messages.call_count == 1
        assert stats.triaged == 1
        assert stats.triage_skipped == 0
        assert stats.sent_to_llm == 1

    def test_failed_triage_call_fails_safe_to_full_evaluation(self, db: Database, settings):
        # A triage error must never be silently treated as "safe to skip" — it should behave as
        # if triage were never configured for that posting.
        company = seed_company(db)
        seed_job(db, settings, company)

        full_eval_sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        full_eval_client = AnthropicClient(api_key=None, model="test-model", client=full_eval_sdk)
        triage_sdk = FakeSdkClient(
            [SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=0, output_tokens=0))]
        )
        triage_client = AnthropicClient(api_key=None, model="test-haiku-model", client=triage_sdk)

        stats = evaluate_all(db, settings, client=full_eval_client, triage_client=triage_client)

        assert full_eval_sdk.messages.call_count == 1
        assert stats.sent_to_llm == 1
        assert stats.triage_skipped == 0

    def test_no_triage_client_skips_triage_entirely(self, db: Database, settings):
        # No triage_model configured (or no triage_client override) — behavior must be identical
        # to before triage existed.
        company = seed_company(db)
        seed_job(db, settings, company)

        full_eval_sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        full_eval_client = AnthropicClient(api_key=None, model="test-model", client=full_eval_sdk)

        stats = evaluate_all(db, settings, client=full_eval_client)

        assert stats.triaged == 0
        assert stats.triage_model is None
        assert stats.sent_to_llm == 1

    def test_limit_counts_triage_calls(self, db: Database, settings):
        company = seed_company(db)
        for i in range(2):
            seed_job(
                db, settings, company, source_job_id=str(i), title=f"Senior Backend Engineer {i}"
            )

        full_eval_sdk = FakeSdkClient([])
        full_eval_client = AnthropicClient(api_key=None, model="test-model", client=full_eval_sdk)
        triage_sdk = FakeSdkClient([triage_response(skip_full_evaluation=True)])
        triage_client = AnthropicClient(api_key=None, model="test-haiku-model", client=triage_sdk)

        stats = evaluate_all(
            db, settings, client=full_eval_client, triage_client=triage_client, limit=1
        )

        assert stats.triaged == 1
        assert full_eval_sdk.messages.call_count == 0

    def test_triage_stats_are_persisted_and_recoverable(self, db: Database, settings):
        company = seed_company(db)
        seed_job(db, settings, company)

        full_eval_client = AnthropicClient(
            api_key=None, model="test-model", client=FakeSdkClient([])
        )
        triage_client = AnthropicClient(
            api_key=None,
            model="test-haiku-model",
            client=FakeSdkClient(
                [triage_response(skip_full_evaluation=True, reason="No overlap.")]
            ),
        )

        stats = evaluate_all(db, settings, client=full_eval_client, triage_client=triage_client)
        recovered = db.latest_evaluation_run()

        assert recovered is not None
        assert recovered.triaged == stats.triaged == 1
        assert recovered.triage_skipped == stats.triage_skipped == 1
        assert recovered.triage_model == stats.triage_model == "test-haiku-model"
        assert recovered.triage_input_tokens == stats.triage_input_tokens


def profile_text(settings) -> str:
    return render_profile_text(load_profile(settings.profile_path))


def full_rubric(settings) -> str:
    return evaluation_rubric_version(
        profile_text(settings),
        settings.anthropic_model,
        settings.anthropic_thinking,
        settings.anthropic_effort,
    )


def triage_rubric(settings) -> str:
    return triage_rubric_version(
        profile_text(settings), settings.triage_model or "", settings.triage_thinking
    )


class TestRubricVersion:
    """The cache is keyed by description hash, so without a rubric stamp a fix to the prompts or
    profile would never reach a posting already judged (observed live: one posting's wrongful
    "not worth applying" would have stood forever after the rubric was corrected)."""

    def _evaluate_once(self, db, settings, input_dict=VALID_EVALUATION):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        client = AnthropicClient(
            api_key=None, model="test-model", client=FakeSdkClient([json_response(input_dict)])
        )
        evaluate_all(db, settings, client=client)
        return job

    def _age(self, db, job):
        db.conn.execute(
            "UPDATE evaluations SET rubric_version = 'older-rubric' WHERE job_id = ?", (job.id,)
        )

    def test_full_evaluation_records_the_current_rubric(self, db: Database, settings):
        job = self._evaluate_once(db, settings)

        assert db.get_evaluation_for_job(job.id).rubric_version == full_rubric(settings)

    def test_triage_skip_records_the_current_rubric(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company)
        triage_client = AnthropicClient(
            api_key=None,
            model="test-haiku-model",
            client=FakeSdkClient([triage_response(skip_full_evaluation=True)]),
        )
        full_client = AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([]))

        evaluate_all(db, settings, client=full_client, triage_client=triage_client)

        assert db.get_evaluation_for_job(job.id).rubric_version == triage_rubric(settings)

    def test_rubric_versions_change_with_the_profile_and_differ_by_kind(self):
        base = evaluation_rubric_version("profile A", "m", None, None)
        assert evaluation_rubric_version("profile B", "m", None, None) != base
        assert evaluation_rubric_version("profile A", "m", None, None) == base
        assert triage_rubric_version("profile A", "m", None) != base

    def test_rubric_versions_change_with_the_model_and_how_it_thinks(self):
        # A new model judges the same prompt differently, so its verdicts are a different rubric.
        base = evaluation_rubric_version("profile", "claude-sonnet-5", "disabled", None)
        assert evaluation_rubric_version("profile", "claude-sonnet-5-5", "disabled", None) != base
        assert evaluation_rubric_version("profile", "claude-sonnet-5", "adaptive", None) != base
        low = evaluation_rubric_version("profile", "claude-sonnet-5", "disabled", "low")
        medium = evaluation_rubric_version("profile", "claude-sonnet-5", "disabled", "medium")
        assert len({base, low, medium}) == 3
        assert triage_rubric_version("profile", "claude-haiku-5-5", None) != triage_rubric_version(
            "profile", "claude-haiku-4-5", None
        )

    def test_a_model_change_makes_its_verdicts_stale(self, db: Database, settings):
        self._evaluate_once(db, settings)

        stats = evaluate_all(
            db, dataclasses.replace(settings, anthropic_model="claude-next"), refresh_stale=True
        )

        assert stats.unverified == 1
        assert stats.cache_hits == 0

    def test_a_triage_prompt_change_leaves_full_evaluations_current(
        self, db: Database, settings, monkeypatch
    ):
        # Observed live: a triage-only fix mid-refresh would otherwise have re-billed every full
        # evaluation just made, though none of them ever saw the triage prompt.
        self._evaluate_once(db, settings)
        monkeypatch.setattr(prompts, "TRIAGE_SYSTEM", prompts.TRIAGE_SYSTEM + " (revised)")
        sdk = FakeSdkClient([])

        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
            refresh_stale=True,
        )

        assert sdk.messages.call_count == 0
        assert stats.cache_hits == 1

    def test_a_triage_prompt_change_makes_triage_screen_outs_stale(
        self, db: Database, settings, monkeypatch
    ):
        company = seed_company(db)
        seed_job(db, settings, company)
        triage_client = AnthropicClient(
            api_key=None,
            model="test-haiku-model",
            client=FakeSdkClient([triage_response(skip_full_evaluation=True)]),
        )
        evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=FakeSdkClient([])),
            triage_client=triage_client,
        )
        monkeypatch.setattr(prompts, "TRIAGE_SYSTEM", prompts.TRIAGE_SYSTEM + " (revised)")

        stats = evaluate_all(db, settings, refresh_stale=True)

        assert stats.unverified == 1
        assert stats.cache_hits == 0

    def test_verdict_from_an_older_rubric_is_reused_by_default(self, db: Database, settings):
        job = self._evaluate_once(db, settings)
        self._age(db, job)
        sdk = FakeSdkClient([])

        stats = evaluate_all(
            db, settings, client=AnthropicClient(api_key=None, model="test-model", client=sdk)
        )

        assert sdk.messages.call_count == 0
        assert stats.cache_hits == 1

    def test_refresh_stale_re_screens_a_verdict_from_an_older_rubric(self, db: Database, settings):
        job = self._evaluate_once(db, settings)
        self._age(db, job)
        rejected = dict(
            VALID_EVALUATION,
            verdict="reject",
            worth_applying=False,
            primary_rejection_reason="Requires Rust.",
        )
        sdk = FakeSdkClient([json_response(rejected)])

        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
            refresh_stale=True,
        )

        assert sdk.messages.call_count == 1
        assert stats.sent_to_llm == 1
        refreshed = db.get_evaluation_for_job(job.id)
        assert refreshed.verdict == Verdict.REJECT
        assert refreshed.rubric_version == full_rubric(settings)

    def test_reverting_a_rubric_change_brings_the_earlier_verdict_back_for_free(
        self, db: Database, settings
    ):
        # Evaluations keep their history, so the verdict made under the restored rubric is still
        # there: a refresh copies it forward instead of paying for a new evaluation.
        job = self._evaluate_once(db, settings)
        experimental = dataclasses.replace(
            db.get_evaluation_for_job(job.id),
            id=None,
            verdict=Verdict.REJECT,
            rubric_version="experimental-rubric",
            created_at=datetime.now(UTC),
        )
        db.save_evaluation(experimental)
        sdk = FakeSdkClient([])

        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
            refresh_stale=True,
        )

        assert sdk.messages.call_count == 0
        assert stats.cache_hits == 1
        current = db.get_evaluation_for_job(job.id)
        assert current.verdict == Verdict.STRONG_MATCH and current.rubric_version == full_rubric(
            settings
        )

    def _refresh_with_a_triage_that_skips(self, db, settings):
        full_sdk = FakeSdkClient([json_response(VALID_EVALUATION)])
        triage_sdk = FakeSdkClient([triage_response(skip_full_evaluation=True)])
        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=full_sdk),
            triage_client=AnthropicClient(
                api_key=None, model="test-haiku-model", client=triage_sdk
            ),
            refresh_stale=True,
        )
        return stats, triage_sdk.messages.call_count, full_sdk.messages.call_count

    def test_triage_cannot_drop_a_posting_a_full_evaluation_shortlisted(
        self, db: Database, settings
    ):
        # Observed in a refresh: one cheap triage call dropped a role the full evaluation had put on
        # the shortlist, and asked again about the same posting it kept it ten times out of ten.
        job = self._evaluate_once(db, settings)
        self._age(db, job)

        stats, triage_calls, full_calls = self._refresh_with_a_triage_that_skips(db, settings)

        assert (triage_calls, full_calls) == (0, 1)
        assert stats.triaged == 0
        assert db.get_evaluation_for_job(job.id).verdict == Verdict.STRONG_MATCH

    def test_a_triage_skip_since_then_does_not_hide_the_shortlisting(self, db: Database, settings):
        job = self._evaluate_once(db, settings)
        shortlisted = db.get_evaluation_for_job(job.id)
        db.save_evaluation(
            dataclasses.replace(
                shortlisted,
                id=None,
                verdict=Verdict.REJECT,
                worth_applying=False,
                model_name="triage:test-haiku-model",
            )
        )
        self._age(db, job)

        _, triage_calls, full_calls = self._refresh_with_a_triage_that_skips(db, settings)

        assert (triage_calls, full_calls) == (0, 1)

    def test_a_posting_the_full_evaluation_rejected_is_still_triaged(self, db: Database, settings):
        job = self._evaluate_once(
            db,
            settings,
            dict(
                VALID_EVALUATION,
                verdict="reject",
                worth_applying=False,
                primary_rejection_reason="Requires Rust.",
            ),
        )
        self._age(db, job)

        stats, triage_calls, full_calls = self._refresh_with_a_triage_that_skips(db, settings)

        assert (triage_calls, full_calls) == (1, 0)
        assert stats.triage_skipped == 1

    def test_refresh_stale_leaves_current_verdicts_alone(self, db: Database, settings):
        self._evaluate_once(db, settings)
        sdk = FakeSdkClient([])

        stats = evaluate_all(
            db,
            settings,
            client=AnthropicClient(api_key=None, model="test-model", client=sdk),
            refresh_stale=True,
        )

        assert sdk.messages.call_count == 0
        assert stats.cache_hits == 1

    def test_refresh_stale_dry_run_counts_stale_verdicts_without_touching_them(
        self, db: Database, settings
    ):
        job = self._evaluate_once(db, settings)
        self._age(db, job)

        stats = evaluate_all(db, settings, refresh_stale=True, dry_run=True)

        assert stats.unverified == 1
        assert stats.cache_hits == 0
        kept = db.get_evaluation_for_job(job.id)
        assert (kept.verdict, kept.rubric_version) == (Verdict.STRONG_MATCH, "older-rubric")
