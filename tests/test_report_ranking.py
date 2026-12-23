"""Tests for the scope-calibration ranking/grouping logic in jobscan.reports.data, including
regression fixtures for the two kinds of stretch the ranking rework was built around.

TestRankingAndGrouping builds Evaluation objects directly (no LLM involved) to unit-test section
placement and within-section sort order precisely. TestRegressionFixtures runs two stretches — a
specialist data-engineering role, and a posting captured live — through the full
evaluate_all() pipeline with a mocked LLM response matching the scope-calibration spec's
documented expected result, to prove the whole pipeline — not just the sort function — places
them correctly.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta

import pytest

from jobscan.db import Database
from jobscan.evaluate import evaluate_all
from jobscan.llm.client import AnthropicClient
from jobscan.models import (
    EvidenceClassification,
    FrontendFit,
    RequirementEvidence,
    RequirementImportance,
    RequirementStrength,
    ScopeFit,
    SpecialistTenureAssessment,
    SpecialistTenureClassification,
    Verdict,
    WorkFit,
    WorkingHoursFit,
)
from jobscan.reports.data import assemble_report_data
from jobscan.reports.json_report import build_json_report
from jobscan.reports.markdown_report import render_markdown
from tests.fakes import FakeSdkClient, json_response, make_evaluation, seed_company, seed_job


class TestRankingAndGrouping:
    def test_strong_match_at_level_is_best_bet(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL))

        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 1
        assert len(data.growth_bets) == 0
        assert len(data.attractive_stretches) == 0

    def test_plausible_match_at_level_is_a_best_bet_too(self, db: Database, settings):
        # Strong vs plausible was the label re-runs resampled most; it no longer splits a tier.
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.PLAUSIBLE_MATCH, ScopeFit.AT_LEVEL))

        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 1

    def test_strong_and_plausible_matches_rank_together_by_their_evidence(
        self, db: Database, settings
    ):
        company = seed_company(db)
        strong = seed_job(db, settings, company, "1", "Strong Label", "x", 190000, 230000)
        plausible = seed_job(db, settings, company, "2", "Plausible Label", "y", 190000, 230000)
        db.save_evaluation(
            make_evaluation(
                strong.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, evidence_coverage_percent=75
            )
        )
        db.save_evaluation(
            make_evaluation(
                plausible.id,
                Verdict.PLAUSIBLE_MATCH,
                ScopeFit.AT_LEVEL,
                evidence_coverage_percent=90,
            )
        )

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["Plausible Label", "Strong Label"]

    def test_each_row_shows_the_evidence_it_ranks_on(self, db: Database, settings):
        # A central requirement met only by transfer outweighs coverage: 78% is the Best Bet and 88%
        # a Growth Bet. The Evidence line shows why.
        company = seed_company(db)
        direct = seed_job(db, settings, company, "1", "All Direct", "x", 190000, 230000)
        transfer = seed_job(db, settings, company, "2", "One By Transfer", "y", 190000, 230000)
        db.save_evaluation(
            make_evaluation(
                direct.id, central_directly_demonstrated=2, evidence_coverage_percent=78
            )
        )
        by_transfer = make_evaluation(
            transfer.id, central_directly_demonstrated=1, evidence_coverage_percent=88
        )
        by_transfer.requirement_evidence.append(
            RequirementEvidence(
                requirement="event streaming",
                importance=RequirementImportance.CENTRAL,
                evidence_classification=EvidenceClassification.CREDIBLY_TRANSFERABLE,
                candidate_evidence="SQS pipelines",
                posting_evidence="Kafka",
            )
        )
        db.save_evaluation(by_transfer)

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["All Direct"]
        assert [r.job.title for r in data.growth_bets] == ["One By Transfer"]
        markdown = render_markdown(data)
        assert (
            "- Evidence: nothing required missing; 0 of 2 central requirements met by transfer, "
            "2 shown directly; 78% coverage"
        ) in markdown
        assert "1 of 2 central requirements met by transfer, 1 shown directly; 88%" in markdown
        counts = build_json_report(data)["growth_bets"][0]["evaluation"]["evidence_counts"]
        assert counts == {
            "required_missing": 0,
            "central": 2,
            "central_transferable": 1,
            "central_direct": 1,
        }

    def test_plausible_match_one_step_up_is_growth_bet(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.PLAUSIBLE_MATCH, ScopeFit.ONE_STEP_UP))

        data = assemble_report_data(db, settings)

        assert len(data.growth_bets) == 1
        assert len(data.best_bets) == 0

    def test_strong_match_one_step_up_is_not_a_best_bet(self, db: Database, settings):
        # strong_match is defined as requiring at_level; if the model ever produces this
        # combination anyway, it must not be silently treated as a confident Best Bet.
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.STRONG_MATCH, ScopeFit.ONE_STEP_UP))

        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 0

    def test_borderline_one_step_up_is_attractive_stretch(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.BORDERLINE, ScopeFit.ONE_STEP_UP))

        data = assemble_report_data(db, settings)

        assert len(data.attractive_stretches) == 1

    def test_borderline_two_plus_steps_up_is_attractive_stretch(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.BORDERLINE, ScopeFit.TWO_PLUS_STEPS_UP))

        data = assemble_report_data(db, settings)

        assert len(data.attractive_stretches) == 1

    def test_borderline_not_worth_applying_is_excluded_from_stretches(self, db: Database, settings):
        # Observed live: a role requiring Rust/Kafka/Kubernetes as core systems the candidate has
        # never touched landed in Attractive Stretches purely because its verdict happened to be
        # "borderline" rather than "reject". worth_applying=False is the model's own explicit
        # judgment that this specific posting isn't realistically attainable despite the verdict
        # label, and must route it out of the stretches section regardless of scope_fit.
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(
            make_evaluation(
                job.id, Verdict.BORDERLINE, ScopeFit.TWO_PLUS_STEPS_UP, worth_applying=False
            )
        )

        data = assemble_report_data(db, settings)

        assert len(data.attractive_stretches) == 0
        assert len(data.best_bets) == 0
        assert len(data.growth_bets) == 0

    def test_reject_is_not_in_any_positive_section(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.REJECT, ScopeFit.TWO_PLUS_STEPS_UP))

        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 0
        assert len(data.growth_bets) == 0
        assert len(data.attractive_stretches) == 0

    def test_below_level_strong_match_is_a_best_bet_flagged_for_leveling(
        self, db: Database, settings
    ):
        # A below-Senior title with pay above the floor and nothing required missing is among the
        # most gettable applications — it once sat in Attractive Stretches as "underusing" the
        # candidate, out of sight of the sections applied from.
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Backend Engineer II", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.STRONG_MATCH, ScopeFit.BELOW_LEVEL))

        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 1 and len(data.attractive_stretches) == 0
        assert "- Level: below yours" in render_markdown(data)

    def test_a_fresh_below_level_match_ranks_above_an_old_at_level_one(
        self, db: Database, settings
    ):
        company = seed_company(db)
        week_ago = (datetime.now(UTC) - timedelta(days=7)).isoformat()
        year_ago = (datetime.now(UTC) - timedelta(days=326)).isoformat()
        old = seed_job(db, settings, company, "1", "Senior Engineer", published_at=year_ago)
        fresh = seed_job(db, settings, company, "2", "Backend Engineer III", published_at=week_ago)
        db.save_evaluation(make_evaluation(old.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL))
        db.save_evaluation(make_evaluation(fresh.id, Verdict.STRONG_MATCH, ScopeFit.BELOW_LEVEL))

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["Backend Engineer III", "Senior Engineer"]

    def test_sorts_by_evidence_coverage_percent_within_section(self, db: Database, settings):
        company = seed_company(db)
        low = seed_job(db, settings, company, "1", "Role A", "x", 190000, 230000)
        high = seed_job(db, settings, company, "2", "Role B", "x", 190000, 230000)
        db.save_evaluation(
            make_evaluation(
                low.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, evidence_coverage_percent=60
            )
        )
        db.save_evaluation(
            make_evaluation(
                high.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, evidence_coverage_percent=95
            )
        )

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["Role B", "Role A"]

    def test_age_orders_a_tier_before_coverage_but_never_before_a_gap(self, db: Database, settings):
        def posting(number: int, title: str, days_old: int, coverage: int, items=()):
            published = (datetime.now(UTC) - timedelta(days=days_old)).isoformat()
            job = seed_job(db, settings, company, str(number), title, published_at=published)
            db.save_evaluation(
                make_evaluation(
                    job.id,
                    Verdict.PLAUSIBLE_MATCH,
                    evidence_coverage_percent=coverage,
                    requirement_evidence=list(items),
                )
            )

        company = seed_company(db)
        posting(1, "Evergreen", days_old=400, coverage=95)
        posting(2, "Month old", days_old=30, coverage=90)
        posting(3, "New", days_old=3, coverage=78)
        posting(4, "New too", days_old=12, coverage=80)  # same band, so coverage decides
        met = RequirementEvidence(
            requirement="GraphQL",
            importance=RequirementImportance.CENTRAL,
            evidence_classification=EvidenceClassification.CREDIBLY_TRANSFERABLE,
            candidate_evidence="REST APIs",
            posting_evidence="GraphQL experience",
        )
        posting(5, "Today, one transfer", days_old=0, coverage=95, items=[met])

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["New too", "New", "Month old", "Evergreen"]
        assert [r.job.title for r in data.growth_bets] == ["Today, one transfer"]
        assert "(400 days ago)" in render_markdown(data)

    def test_compensation_does_not_override_evidence_coverage(self, db: Database, settings):
        # The core anti-goal from the spec: a much higher salary must not out-rank a role the
        # candidate is more credibly positioned to win.
        company = seed_company(db)
        high_pay_weak_fit = seed_job(
            db, settings, company, "1", "Elite Co Role", "x", 260000, 300000
        )
        modest_pay_strong_fit = seed_job(
            db, settings, company, "2", "Solid Role", "x", 175000, 210000
        )
        db.save_evaluation(
            make_evaluation(
                high_pay_weak_fit.id,
                Verdict.STRONG_MATCH,
                ScopeFit.AT_LEVEL,
                evidence_coverage_percent=65,
            )
        )
        db.save_evaluation(
            make_evaluation(
                modest_pay_strong_fit.id,
                Verdict.STRONG_MATCH,
                ScopeFit.AT_LEVEL,
                evidence_coverage_percent=92,
            )
        )

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["Solid Role", "Elite Co Role"]

    def test_compensation_breaks_ties_between_equally_credible_roles(self, db: Database, settings):
        company = seed_company(db)
        lower_pay = seed_job(db, settings, company, "1", "Role Low Pay", "x", 205000, 205000)
        higher_pay = seed_job(db, settings, company, "2", "Role High Pay", "x", 230000, 230000)
        db.save_evaluation(
            make_evaluation(
                lower_pay.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, evidence_coverage_percent=85
            )
        )
        db.save_evaluation(
            make_evaluation(
                higher_pay.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, evidence_coverage_percent=85
            )
        )

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["Role High Pay", "Role Low Pay"]

    def test_sorts_by_required_gaps_count(self, db: Database, settings):
        company = seed_company(db)
        many_gaps = seed_job(db, settings, company, "1", "Role Gaps", "x", 190000, 230000)
        few_gaps = seed_job(db, settings, company, "2", "Role Clean", "x", 190000, 230000)
        db.save_evaluation(
            make_evaluation(
                many_gaps.id,
                Verdict.BORDERLINE,
                ScopeFit.ONE_STEP_UP,
                evidence_coverage_percent=70,
                required_gaps=["a", "b", "c"],
            )
        )
        db.save_evaluation(
            make_evaluation(
                few_gaps.id,
                Verdict.BORDERLINE,
                ScopeFit.ONE_STEP_UP,
                evidence_coverage_percent=70,
                required_gaps=[],
            )
        )

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.attractive_stretches] == ["Role Clean", "Role Gaps"]

    def test_growth_bets_never_appear_in_best_bets_regardless_of_salary(
        self, db: Database, settings
    ):
        company = seed_company(db)
        best = seed_job(db, settings, company, "1", "At Level Role", "x", 205000, 205000)
        growth = seed_job(db, settings, company, "2", "One Step Up Role", "x", 260000, 300000)
        db.save_evaluation(
            make_evaluation(
                best.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, evidence_coverage_percent=80
            )
        )
        db.save_evaluation(
            make_evaluation(
                growth.id,
                Verdict.PLAUSIBLE_MATCH,
                ScopeFit.ONE_STEP_UP,
                evidence_coverage_percent=95,
            )
        )

        data = assemble_report_data(db, settings)

        assert [r.job.title for r in data.best_bets] == ["At Level Role"]
        assert [r.job.title for r in data.growth_bets] == ["One Step Up Role"]


class TestScopeFollowsRequirementEvidence:
    # A Software Engineer II posting: identical evidence on consecutive days, labelled one_step_up
    # then at_level — Growth Bet, then Best Bet.
    @staticmethod
    def _gap() -> RequirementEvidence:
        return RequirementEvidence(
            requirement="production Go",
            importance=RequirementImportance.CENTRAL,
            evidence_classification=EvidenceClassification.NOT_DEMONSTRATED,
            candidate_evidence="none",
            posting_evidence="5+ years of Go",
        )

    def _section(self, db, settings) -> str:
        data = assemble_report_data(db, settings)
        for name in ("best_bets", "growth_bets", "attractive_stretches"):
            if getattr(data, name):
                return name
        return "rejected"

    def _seed(self, db, settings, verdict, scope_fit, **changes):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Software Engineer II", "x", 190000, 230000)
        evaluation = dataclasses.replace(
            make_evaluation(job.id, verdict, scope_fit, central_directly_demonstrated=2), **changes
        )
        db.save_evaluation(evaluation)
        return evaluation

    def test_clean_evidence_labelled_one_step_up_is_at_level(self, db: Database, settings):
        self._seed(db, settings, Verdict.PLAUSIBLE_MATCH, ScopeFit.ONE_STEP_UP)
        assert self._section(db, settings) == "best_bets"

    def test_an_undemonstrated_central_requirement_makes_at_level_one_step_up(
        self, db: Database, settings
    ):
        base = make_evaluation(
            1, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, central_directly_demonstrated=2
        )
        self._seed(
            db,
            settings,
            Verdict.STRONG_MATCH,
            ScopeFit.AT_LEVEL,
            requirement_evidence=base.requirement_evidence + [self._gap()],
        )
        data = assemble_report_data(db, settings)
        assert [r.evaluation.verdict for r in data.growth_bets] == [Verdict.PLAUSIBLE_MATCH]

    def test_insufficient_specialist_tenure_makes_at_level_one_step_up(
        self, db: Database, settings
    ):
        tenure = SpecialistTenureAssessment(
            classification=SpecialistTenureClassification.INSUFFICIENT,
            specialty="data engineering",
            explanation="x",
        )
        self._seed(
            db,
            settings,
            Verdict.PLAUSIBLE_MATCH,
            ScopeFit.AT_LEVEL,
            specialist_tenure_assessment=tenure,
        )
        assert self._section(db, settings) == "growth_bets"

    def test_staff_signals_block_a_raise(self, db: Database, settings):
        self._seed(
            db,
            settings,
            Verdict.PLAUSIBLE_MATCH,
            ScopeFit.ONE_STEP_UP,
            hidden_staff_signals=["set technical direction across several teams"],
        )
        assert self._section(db, settings) == "growth_bets"

    def test_staff_signals_never_force_a_drop(self, db: Database, settings):
        # An at_level strong match whose staff list held "we do not have a QA team".
        self._seed(
            db,
            settings,
            Verdict.STRONG_MATCH,
            ScopeFit.AT_LEVEL,
            hidden_staff_signals=["we do not have a QA team"],
        )
        assert self._section(db, settings) == "best_bets"

    def test_other_labels_and_missing_evidence_are_left_alone(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Software Engineer II", "x", 190000, 230000)
        db.save_evaluation(
            make_evaluation(job.id, Verdict.PLAUSIBLE_MATCH, ScopeFit.ONE_STEP_UP)
        )  # no evidence items
        assert len(assemble_report_data(db, settings).growth_bets) == 1


class TestTiersFollowWhatTheCandidateLacks:
    # Observed: one posting's "experience shipping web apps using declarative UI frameworks like React
    # or Vue", filed as a secondary, weakly inferred requirement of a plausible_match at level, made a
    # Best Bet of a frontend stretch — and Best Bets ran to 61.
    @staticmethod
    def _item(
        stated_as: RequirementStrength,
        evidence: EvidenceClassification,
        text: str = "React or Vue web apps",
        importance: RequirementImportance = RequirementImportance.SECONDARY,
    ):
        return RequirementEvidence(
            requirement=text,
            importance=importance,
            evidence_classification=evidence,
            candidate_evidence="x",
            posting_evidence="y",
            stated_as=stated_as,
        )

    def _section(self, db, settings, verdict, scope_fit, items) -> str:
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        base = make_evaluation(job.id, verdict, scope_fit, central_directly_demonstrated=2)
        db.save_evaluation(
            dataclasses.replace(base, requirement_evidence=base.requirement_evidence + items)
        )
        data = assemble_report_data(db, settings)
        return next(
            name
            for name in ("best_bets", "growth_bets", "attractive_stretches")
            if getattr(data, name)
        )

    def test_one_missing_required_qualification_makes_a_strong_match_a_growth_bet(
        self, db: Database, settings
    ):
        items = [self._item(RequirementStrength.REQUIRED, EvidenceClassification.WEAKLY_INFERRED)]
        assert (
            self._section(db, settings, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, items)
            == "growth_bets"
        )

    def test_two_missing_required_qualifications_make_it_a_stretch(self, db: Database, settings):
        items = [
            self._item(RequirementStrength.REQUIRED, EvidenceClassification.WEAKLY_INFERRED),
            self._item(
                RequirementStrength.STRONGLY_IMPLIED,
                EvidenceClassification.NOT_DEMONSTRATED,
                "LLM features",
            ),
        ]
        assert (
            self._section(db, settings, Verdict.PLAUSIBLE_MATCH, ScopeFit.AT_LEVEL, items)
            == "attractive_stretches"
        )

    def test_preferred_or_transferable_items_keep_a_strong_match_a_best_bet(
        self, db: Database, settings
    ):
        items = [
            self._item(RequirementStrength.PREFERRED, EvidenceClassification.NOT_DEMONSTRATED),
            self._item(
                RequirementStrength.REQUIRED,
                EvidenceClassification.CREDIBLY_TRANSFERABLE,
                "consumer scale",
            ),
        ]
        assert (
            self._section(db, settings, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, items)
            == "best_bets"
        )

    @pytest.mark.parametrize(
        ("confidence", "section"), [(0.3, "attractive_stretches"), (0.5, "best_bets")]
    )
    def test_a_match_the_model_barely_believes_is_a_stretch(
        self, db: Database, settings, confidence: float, section: str
    ):
        # Observed: a posting with a company blurb and no requirements had none missing, so it came
        # out a Best Bet at 0.3 confidence.
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Platform Engineer", "x", 190000, 230000)
        db.save_evaluation(make_evaluation(job.id, Verdict.PLAUSIBLE_MATCH, confidence=confidence))

        data = assemble_report_data(db, settings)

        assert [row.job.id for row in getattr(data, section)] == [job.id]

    # A central requirement met only by transfer competes against applicants who have the thing
    # itself (REST APIs against a team whose API layer is GraphQL), so it counts like a missing one.
    def test_a_central_requirement_met_only_by_transfer_makes_a_strong_match_a_growth_bet(
        self, db: Database, settings
    ):
        items = [
            self._item(
                RequirementStrength.REQUIRED,
                EvidenceClassification.CREDIBLY_TRANSFERABLE,
                "typed API layer, ideally GraphQL",
                RequirementImportance.CENTRAL,
            )
        ]
        assert (
            self._section(db, settings, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, items)
            == "growth_bets"
        )

    def test_a_transfer_and_a_missing_qualification_make_it_a_stretch(self, db: Database, settings):
        items = [
            self._item(
                RequirementStrength.REQUIRED,
                EvidenceClassification.CREDIBLY_TRANSFERABLE,
                "Node.js services",
                RequirementImportance.CENTRAL,
            ),
            self._item(RequirementStrength.REQUIRED, EvidenceClassification.WEAKLY_INFERRED),
        ]
        assert (
            self._section(db, settings, Verdict.PLAUSIBLE_MATCH, ScopeFit.AT_LEVEL, items)
            == "attractive_stretches"
        )

    def test_one_step_up_with_a_central_transfer_and_nothing_else_stays_a_growth_bet(
        self, db: Database, settings
    ):
        items = [
            self._item(
                RequirementStrength.REQUIRED,
                EvidenceClassification.CREDIBLY_TRANSFERABLE,
                "Kafka pipelines",
                RequirementImportance.CENTRAL,
            )
        ]
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior Backend Engineer", "x", 190000, 230000)
        base = make_evaluation(
            job.id,
            Verdict.PLAUSIBLE_MATCH,
            ScopeFit.ONE_STEP_UP,
            central_directly_demonstrated=2,
            hidden_staff_signals=["sets direction across teams"],
        )
        db.save_evaluation(
            dataclasses.replace(base, requirement_evidence=base.requirement_evidence + items)
        )
        assert [r.job.title for r in assemble_report_data(db, settings).growth_bets] == [
            "Senior Backend Engineer"
        ]

    def test_fewer_missing_qualifications_rank_first_within_a_tier(self, db: Database, settings):
        company = seed_company(db)
        for source_id, title, items in (
            (
                "1",
                "One Gap",
                [self._item(RequirementStrength.REQUIRED, EvidenceClassification.WEAKLY_INFERRED)],
            ),
            ("2", "No Gaps", []),
        ):
            job = seed_job(
                db, settings, company, source_id, title, f"posting {source_id}", 190000, 230000
            )
            base = make_evaluation(
                job.id,
                Verdict.PLAUSIBLE_MATCH,
                ScopeFit.ONE_STEP_UP,
                evidence_coverage_percent=60,
                hidden_staff_signals=["sets direction across teams"],
            )
            db.save_evaluation(dataclasses.replace(base, requirement_evidence=items))

        assert [r.job.title for r in assemble_report_data(db, settings).growth_bets] == [
            "No Gaps",
            "One Gap",
        ]


class TestDayToDayWorkCapsTheTier:
    # Observed: a JavaScript tooling team ("a full-stack software engineer" on "the open source
    # tools that empower the JavaScript ecosystem") came out a plausible match because its list
    # accepted C#.
    def _section(self, db, settings, work_fit) -> str:
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Software Engineer III", "x", 190000, 230000)
        evaluation = make_evaluation(
            job.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, central_directly_demonstrated=2
        )
        db.save_evaluation(dataclasses.replace(evaluation, work_fit=work_fit))
        data = assemble_report_data(db, settings)
        return next(
            name
            for name in ("best_bets", "growth_bets", "attractive_stretches")
            if getattr(data, name)
        )

    @pytest.mark.parametrize(
        "work_fit, section",
        [
            (WorkFit.IN_LANE, "best_bets"),
            (None, "best_bets"),  # not assessed: no cap
            (WorkFit.PARTLY_OUTSIDE, "growth_bets"),
            (WorkFit.OUTSIDE, "attractive_stretches"),
        ],
    )
    def test_work_outside_the_lane_caps_a_strong_match(
        self, db: Database, settings, work_fit, section
    ):
        assert self._section(db, settings, work_fit) == section

    def test_the_cap_never_lifts_a_lower_tier(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Software Engineer III", "x", 190000, 230000)
        evaluation = make_evaluation(job.id, Verdict.BORDERLINE, ScopeFit.TWO_PLUS_STEPS_UP)
        db.save_evaluation(dataclasses.replace(evaluation, work_fit=WorkFit.PARTLY_OUTSIDE))
        assert len(assemble_report_data(db, settings).attractive_stretches) == 1

    def test_the_report_says_what_the_job_is(self, db: Database, settings):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Software Engineer III", "x", 190000, 230000)
        evaluation = make_evaluation(
            job.id, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, central_directly_demonstrated=2
        )
        db.save_evaluation(
            dataclasses.replace(
                evaluation,
                day_to_day_work="Maintaining npm, a Node.js package manager.",
                work_fit=WorkFit.OUTSIDE,
            )
        )
        markdown = render_markdown(assemble_report_data(db, settings))
        assert (
            "- Day to day: Maintaining npm, a Node.js package manager. — outside your lane"
            in markdown
        )
        assert "the day-to-day work is outside your lane" in markdown


class TestWorkingHours:
    # Observed live: a posting's "ideally with the ability to work within Eastern Time hours" came
    # out a strong-match Best Bet for a Pacific-time candidate.
    QUOTE = "ideally with the ability to work within Eastern Time hours"

    def _seed(self, db, settings, verdict, scope_fit, fit, worth_applying=True):
        company = seed_company(db)
        job = seed_job(db, settings, company, "1", "Senior .NET Developer", "x", 153000, 214000)
        db.save_evaluation(
            dataclasses.replace(
                make_evaluation(job.id, verdict, scope_fit, worth_applying=worth_applying),
                working_hours_quote=self.QUOTE,
                working_hours_fit=fit,
            )
        )

    @pytest.mark.parametrize(
        "verdict, scope_fit",
        [
            (Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL),
            (Verdict.PLAUSIBLE_MATCH, ScopeFit.ONE_STEP_UP),
            (Verdict.BORDERLINE, ScopeFit.ONE_STEP_UP),
        ],
    )
    def test_hours_that_fail_the_filter_reject_whatever_the_verdict(
        self, db: Database, settings, verdict, scope_fit
    ):
        self._seed(db, settings, verdict, scope_fit, WorkingHoursFit.CONFLICTS)

        data = assemble_report_data(db, settings)

        assert data.best_bets == data.growth_bets == data.attractive_stretches == []
        markdown = render_markdown(data)
        assert "working hours fail the hours filter" in markdown
        assert self.QUOTE in markdown

    def test_compatible_hours_change_nothing(self, db: Database, settings):
        self._seed(
            db, settings, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, WorkingHoursFit.COMPATIBLE
        )

        assert len(assemble_report_data(db, settings).best_bets) == 1


class TestFrontendFit:
    # Without professional React or Angular experience, a role whose work is half React features goes
    # to applicants who have it, however well the backend half fits.
    WORK = "Shipping product features across a React frontend and the Python API behind it."

    def _seed(self, db, settings, verdict, scope_fit, fit):
        company = seed_company(db)
        job = seed_job(
            db, settings, company, "1", "Senior Full-Stack Engineer", "x", 190000, 230000
        )
        db.save_evaluation(
            dataclasses.replace(
                make_evaluation(job.id, verdict, scope_fit),
                day_to_day_work=self.WORK,
                frontend_fit=fit,
            )
        )

    @pytest.mark.parametrize(
        "verdict, scope_fit",
        [
            (Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL),
            (Verdict.PLAUSIBLE_MATCH, ScopeFit.ONE_STEP_UP),
            (Verdict.BORDERLINE, ScopeFit.ONE_STEP_UP),
        ],
    )
    def test_frontend_heavy_work_leaves_the_shortlist_whatever_the_verdict(
        self, db: Database, settings, verdict, scope_fit
    ):
        self._seed(db, settings, verdict, scope_fit, FrontendFit.TOO_HEAVY)

        data = assemble_report_data(db, settings)

        assert data.best_bets == data.growth_bets == data.attractive_stretches == []
        markdown = render_markdown(data)
        assert f"{verdict.value}, but frontend-heavy" in markdown
        assert f"more frontend work than your profile accepts: {self.WORK}" in markdown

    @pytest.mark.parametrize("fit", [FrontendFit.COMPATIBLE, None])  # None: not assessed
    def test_an_accepted_frontend_share_changes_nothing(self, db: Database, settings, fit):
        self._seed(db, settings, Verdict.STRONG_MATCH, ScopeFit.AT_LEVEL, fit)

        assert len(assemble_report_data(db, settings).best_bets) == 1


DATA_STRETCH_DESCRIPTION = (
    "About Tyrell Corporation: we run the routing and billing platform behind thousands of "
    "regional trucking fleets. About the Role: Foremost a software engineer. You exemplify high code "
    "quality and guide others, and have at least 5 years of industry experience as a data "
    "engineer or similar role. You are an expert in Python and possess fluency in SQL and have "
    "developed maintainable data pipelines with each. Hands-on with architecting solutions. You "
    "have designed several data pipelines from start to finish. Choosing appropriate "
    "technologies, building, testing and rollout. Experience with asynchronous systems. You are "
    "comfortable identifying and applying APIs, streaming, multithreading, and other "
    "asynchronous approaches to the right problems. ML/AI-aware. You have working knowledge of "
    "how ML/AI applications are deployed and monitored. Here's How You Will Make an Impact: "
    "Establish data architecture processes and practices that can be scheduled, automated, "
    "replicated and serve as standards for other teams to leverage. Location: This role is "
    "remote in the United States, Canada, or some countries in South America. Compensation: The "
    "anticipated total compensation for this role is $165,000 - $221,000, depending on factors "
    "such as experience, skills, location, and internal equity. Our total compensation package "
    "may include base salary, equity, and annual bonus."
)

DATA_STRETCH_EXPECTED_RESPONSE = {
    "verdict": "borderline",
    "confidence": 0.6,
    "scope_fit": "two_plus_steps_up",
    "evidence_coverage_percent": 55,
    "specialist_tenure_assessment": {
        "classification": "adjacent",
        "specialty": "data engineering",
        "explanation": "Candidate has one demonstrated end-to-end Databricks pipeline but not "
        "5+ years specifically as a dedicated data engineer designing several pipelines from scratch.",
    },
    "requirement_evidence": [
        {
            "requirement": "5+ years as a data engineer or similar",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "credibly_transferable",
            "candidate_evidence": "~15 years general software engineering including one Databricks pipeline.",
            "posting_evidence": "have at least 5 years of industry experience as a data engineer or similar role",
        },
        {
            "requirement": "Designed several data pipelines from start to finish",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "weakly_inferred",
            "candidate_evidence": "One clearly demonstrated end-to-end pipeline, not several.",
            "posting_evidence": "You have designed several data pipelines from start to finish",
        },
    ],
    "growth_dimensions": [
        "Specialized data-engineering tenure (5+ years dedicated)",
        "Repeated pipeline design across several greenfield efforts",
        "Establishing org-wide data architecture standards",
    ],
    "hidden_staff_signals": [
        "Establish data architecture processes and standards for other teams to leverage",
    ],
    "is_product_company": True,
    "compensation_assessment": "Published as total compensation ($165,000-$221,000), not a "
    "clear base salary figure. Treat as compensation-unverified under the strict base-salary "
    "requirement despite the midpoint nominally clearing $200,000.",
    "remote_employment_verification": "Remote in the United States (also Canada/South America), "
    "no state-specific exclusion for Washington noted.",
    "day_to_day_work": "Building backend services.",
    "work_fit": "in_lane",
    "frontend_fit": "compatible",
    "working_hours_quote": "",
    "working_hours_fit": "compatible",
    "required_matches": ["Python", "SQL", "automated testing", "maintainable pipeline experience"],
    "required_gaps": [
        "5+ years specifically as a dedicated data engineer",
        "Several independently designed data pipelines (only one demonstrated)",
        "Establishing reusable data-architecture standards across teams",
    ],
    "preferred_only_gaps": ["ML/AI deployment awareness"],
    "minor_caveats": ["Compensation published as total comp, not base"],
    "evidence": [
        '"have at least 5 years of industry experience as a data engineer"',
        '"designed several data pipelines from start to finish"',
    ],
    "credibility_assessment": "Attractive technical overlap but the role expects specialized, "
    "repeated data-engineering tenure and org-wide standard-setting the candidate hasn't demonstrated.",
    "why_this_is_or_is_not_gettable": "A genuine stretch: strong Python/SQL/pipeline overlap "
    "makes an application reasonable, but the specialized-tenure and repeated-pipeline "
    "expectations mean this is not a confident near-term win.",
    "primary_rejection_reason": "Requires specialized, repeated data-engineering tenure "
    "(5+ years dedicated, several pipelines from scratch) beyond the one demonstrated pipeline.",
    "worth_applying": True,
}

STARK_DESCRIPTION = (
    "Stark Industries gives app businesses the infrastructure and tools to build, run, and improve "
    "their monetization. We process $16B+ in annual purchase volume. We're a remote-first team "
    "of 150+ people across 25+ countries. The systems you'll build here manage billions of "
    "dollars and touch hundreds of millions of end users. THE ROLE: design, build, ship, and own "
    "end-to-end product features used by thousands of developers and hundreds of millions of "
    "end-users. ABOUT YOU: You have 8+ years of experience as a backend engineer designing "
    "complex, fast-growing systems that didn't exist before you. You can write advanced SQL "
    "statements. You're a builder, not an implementer: scoping, prioritizing, and driving "
    "rollout in partnership with our Product team. WITHIN THE FIRST 12 MONTHS: Have your own "
    "initiatives for improving our products. Push the org to improve reliability, scalability, "
    "and performance. WHAT WE OFFER: Competitive equity in a fast-growing Series C startup. "
    "Compensation: $230K, Offers Equity."
)

STARK_EXPECTED_RESPONSE = {
    "verdict": "borderline",
    "confidence": 0.55,
    "scope_fit": "two_plus_steps_up",
    "evidence_coverage_percent": 50,
    "specialist_tenure_assessment": {
        "classification": "not_applicable",
        "specialty": "",
        "explanation": "Not a specialty-tenure question — this is about general backend scale/ownership depth.",
    },
    "requirement_evidence": [
        {
            "requirement": "8+ years building complex, fast-growing systems from scratch",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "weakly_inferred",
            "candidate_evidence": "~15 years general backend experience, not specifically repeated greenfield systems at this scale.",
            "posting_evidence": "8+ years of experience as a backend engineer designing complex, fast-growing systems that didn't exist before you",
        },
    ],
    "growth_dimensions": [
        "Systems operating at billions-of-dollars / hundreds-of-millions-of-users scale",
        "Repeated zero-to-one ownership of systems that didn't exist before",
        "Driving product rollout and org-wide reliability push, not just implementation",
    ],
    "hidden_staff_signals": [
        "Small, highly selective remote company with a compressed seniority ladder",
        "$230,000 salary paired with extremely broad ownership (problem scoping through long-term maintenance)",
        "Push the org to improve reliability, scalability, and performance",
        "Systems manage billions of dollars and touch hundreds of millions of end users",
    ],
    "is_product_company": True,
    "compensation_assessment": "Published as $230K flat, well above the $200,000 minimum — "
    "compensation is not the blocker here, but per the compensation rule this does not "
    "compensate for the scope mismatch.",
    "remote_employment_verification": "Remote-first team, described as 'Americas' — plausibly open to Washington.",
    "day_to_day_work": "Building backend services.",
    "work_fit": "in_lane",
    "frontend_fit": "compatible",
    "working_hours_quote": "",
    "working_hours_fit": "compatible",
    "required_matches": ["SQL", "backend ownership", "production feature delivery", "mentorship"],
    "required_gaps": [
        "8+ years designing complex systems from scratch at this scale",
        "Track record operating extremely large distributed systems (billions of dollars, hundreds of millions of users)",
        "Repeated zero-to-one ownership",
    ],
    "preferred_only_gaps": ["SDK-building experience", "mobile in-app-purchase domain knowledge"],
    "minor_caveats": [],
    "evidence": [
        '"systems you\'ll build here manage billions of dollars and touch hundreds of millions of end users"'
    ],
    "credibility_assessment": "Strong general backend/SQL overlap, but the combination of scale, "
    "repeated zero-to-one ownership, and hidden staff-level signals make this a stretch, not an at-level match.",
    "why_this_is_or_is_not_gettable": "Aspirational: excellent pay and genuine backend overlap, "
    "but the compressed ladder and billions-of-dollars scale mean this is a two-plus-step stretch, not a credible near-term win.",
    "primary_rejection_reason": "Combines extreme production scale, repeated zero-to-one system "
    "ownership, and hidden staff-level scope at a small, highly selective company — two or more "
    "unproven dimensions beyond demonstrated experience.",
    "worth_applying": True,
}

SYNTHETIC_AT_LEVEL_DESCRIPTION = (
    "We are a mid-size, established fintech product company with dedicated Staff and Principal "
    "Engineer tracks above Senior. We're hiring a Senior Backend Engineer to join our payments "
    "platform team. Requirements: 5+ years of professional software engineering experience. "
    "Strong experience with Python or C# and SQL. Experience building and maintaining REST APIs "
    "and integrating with third-party services. Experience with a major cloud provider (Azure, "
    "AWS, or GCP). You will own and improve existing services within an established team, "
    "participate in architecture discussions alongside our staff engineers, write automated "
    "tests, deploy through CI/CD, and take part in production on-call and troubleshooting. "
    "Mentoring junior engineers and participating in code review is expected. The base salary "
    "range for this role is $175,000 - $210,000 per year."
)

SYNTHETIC_AT_LEVEL_EXPECTED_RESPONSE = {
    "verdict": "strong_match",
    "confidence": 0.85,
    "scope_fit": "at_level",
    "evidence_coverage_percent": 88,
    "specialist_tenure_assessment": {
        "classification": "not_applicable",
        "specialty": "",
        "explanation": "No specialty tenure requirement beyond general backend experience.",
    },
    "requirement_evidence": [
        {
            "requirement": "5+ years professional software engineering",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "directly_demonstrated",
            "candidate_evidence": "~15 years of general software-engineering experience.",
            "posting_evidence": "5+ years of professional software engineering experience",
        },
        {
            "requirement": "Python or C# and SQL",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "directly_demonstrated",
            "candidate_evidence": "Strong C#, Python and SQL Server experience.",
            "posting_evidence": "Strong experience with Python or C# and SQL",
        },
        {
            "requirement": "REST APIs and third-party integrations",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "directly_demonstrated",
            "candidate_evidence": "REST API design and third-party integration experience.",
            "posting_evidence": "Experience building and maintaining REST APIs and integrating with third-party services",
        },
        {
            "requirement": "Major cloud provider",
            "stated_as": "required",
            "importance": "central",
            "evidence_classification": "directly_demonstrated",
            "candidate_evidence": "Strong Azure experience.",
            "posting_evidence": "Experience with a major cloud provider (Azure, AWS, or GCP)",
        },
    ],
    "growth_dimensions": [],
    "hidden_staff_signals": [],
    "is_product_company": True,
    "compensation_assessment": "Published base salary range $175,000-$210,000, midpoint "
    "$192,500, comfortably clears the $200,000 minimum.",
    "remote_employment_verification": "No location restriction noted; treated as open to Washington-based remote.",
    "day_to_day_work": "Building backend services.",
    "work_fit": "in_lane",
    "frontend_fit": "compatible",
    "working_hours_quote": "",
    "working_hours_fit": "compatible",
    "required_matches": [
        "Python/C#",
        "SQL",
        "REST APIs",
        "Azure",
        "testing/CI/CD",
        "production support",
        "mentoring",
    ],
    "required_gaps": [],
    "preferred_only_gaps": [],
    "minor_caveats": [],
    "evidence": [
        '"own and improve existing services within an established team"',
        '"participate in architecture discussions alongside our staff engineers"',
    ],
    "credibility_assessment": "Strong, direct match across every central requirement at ordinary senior scope.",
    "why_this_is_or_is_not_gettable": "Highly gettable: every central requirement is directly "
    "demonstrated, the company has an established Staff/Principal track above Senior (making the "
    "title credible), and the role is collaborative rather than sole-ownership scope.",
    "primary_rejection_reason": None,
    "worth_applying": True,
}


class TestRegressionFixtures:
    def test_data_engineering_stretch_lands_in_attractive_stretches_not_best_or_growth_bets(
        self, db: Database, settings
    ):
        company = seed_company(db, "Tyrell Corporation")
        seed_job(
            db,
            settings,
            company,
            "2",
            "Senior Software Engineer, Data",
            DATA_STRETCH_DESCRIPTION,
            165000,
            221000,
        )
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(DATA_STRETCH_EXPECTED_RESPONSE)]),
        )

        evaluate_all(db, settings, client=client)
        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 0
        assert len(data.growth_bets) == 0
        assert len(data.attractive_stretches) == 1
        row = data.attractive_stretches[0]
        assert row.evaluation.scope_fit == ScopeFit.TWO_PLUS_STEPS_UP
        assert row.evaluation.verdict == Verdict.BORDERLINE
        assert (
            row.evaluation.specialist_tenure_assessment.classification
            == SpecialistTenureClassification.ADJACENT
        )

    def test_stark_lands_in_attractive_stretches_with_hidden_staff_signals(
        self, db: Database, settings
    ):
        company = seed_company(db, "Stark Industries")
        seed_job(
            db,
            settings,
            company,
            "c6d43e21",
            "Senior Backend Engineer",
            STARK_DESCRIPTION,
            230000,
            230000,
        )
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(STARK_EXPECTED_RESPONSE)]),
        )

        evaluate_all(db, settings, client=client)
        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 0
        assert len(data.attractive_stretches) == 1
        row = data.attractive_stretches[0]
        assert row.evaluation.scope_fit == ScopeFit.TWO_PLUS_STEPS_UP
        assert len(row.evaluation.hidden_staff_signals) >= 2
        # The $230K salary must not have promoted this into Best Bets.
        assert row not in data.best_bets

    def test_synthetic_at_level_fixture_lands_in_best_bets(self, db: Database, settings):
        company = seed_company(db, "GoodFit Fintech")
        seed_job(
            db,
            settings,
            company,
            "1",
            "Senior Backend Engineer",
            SYNTHETIC_AT_LEVEL_DESCRIPTION,
            175000,
            210000,
        )
        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient([json_response(SYNTHETIC_AT_LEVEL_EXPECTED_RESPONSE)]),
        )

        evaluate_all(db, settings, client=client)
        data = assemble_report_data(db, settings)

        assert len(data.best_bets) == 1
        assert data.best_bets[0].evaluation.scope_fit == ScopeFit.AT_LEVEL
        assert data.best_bets[0].evaluation.verdict == Verdict.STRONG_MATCH

    def test_synthetic_fixture_ranks_in_best_bets_above_both_higher_paying_stretches(
        self, db: Database, settings
    ):
        """End-to-end proof of the spec's central anti-goal: Stark Industries ($230K) and Tyrell
        Industries must not outrank a genuinely at-level, lower-paying role — because they're not
        even in the same report section."""
        freight = seed_company(db, "Tyrell Corporation")
        seed_job(
            db,
            settings,
            freight,
            "2",
            "Senior Software Engineer, Data",
            DATA_STRETCH_DESCRIPTION,
            165000,
            221000,
        )
        stark = seed_company(db, "Stark Industries")
        seed_job(
            db,
            settings,
            stark,
            "c6d43e21",
            "Senior Backend Engineer",
            STARK_DESCRIPTION,
            230000,
            230000,
        )
        goodfit = seed_company(db, "GoodFit Fintech")
        seed_job(
            db,
            settings,
            goodfit,
            "1",
            "Senior Backend Engineer",
            SYNTHETIC_AT_LEVEL_DESCRIPTION,
            175000,
            210000,
        )

        client = AnthropicClient(
            api_key=None,
            model="test-model",
            client=FakeSdkClient(
                [
                    json_response(DATA_STRETCH_EXPECTED_RESPONSE),
                    json_response(STARK_EXPECTED_RESPONSE),
                    json_response(SYNTHETIC_AT_LEVEL_EXPECTED_RESPONSE),
                ]
            ),
        )
        evaluate_all(db, settings, client=client)
        data = assemble_report_data(db, settings)

        assert [r.company.name for r in data.best_bets] == ["GoodFit Fintech"]
        assert {r.company.name for r in data.attractive_stretches} == {
            "Tyrell Corporation",
            "Stark Industries",
        }

        markdown = render_markdown(data)
        best_bets_index = markdown.index("## Best Bets")
        stretches_index = markdown.index("## Attractive Stretches")
        stark_index = markdown.index("Stark Industries")
        assert best_bets_index < markdown.index("### GoodFit Fintech") < stretches_index
        assert stretches_index < stark_index  # not in the Apply next list above, either
        # Every shortlisted role carries its link, Stretches included (they once had none).
        assert "- Apply: https://vandelay.example/jobs/c6d43e21/apply" in markdown[stretches_index:]
