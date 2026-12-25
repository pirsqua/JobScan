"""Assembles the data reports are rendered from: pulls together jobs, companies, evaluations and
the most recent crawl_run row into one structure the markdown/csv/json renderers all share.

Grouping and ranking implement the scope-calibration ranking order: verdict alone isn't enough —
a "plausible_match" that is actually a hidden-staff-level stretch must not outrank a genuinely
at-level "plausible_match", and compensation is a clamped tiebreaker, not an unbounded score.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, replace

from jobscan.applications import (
    Application,
    Pass,
    Pause,
    load_applications,
    load_passes,
    load_pauses,
    normalize_url,
)
from jobscan.config import Settings
from jobscan.db import Database
from jobscan.filters import apply_factual_filters
from jobscan.models import (
    Company,
    CrawlRunStats,
    EvaluateStats,
    Evaluation,
    EvidenceClassification,
    Interest,
    InterestJudgment,
    JobPosting,
    RequirementImportance,
    RequirementStrength,
    ScopeFit,
    SpecialistTenureClassification,
    Verdict,
    WorkFit,
)
from jobscan.parsing import annualize
from jobscan.timeutil import SEATTLE_TZ, now_seattle


@dataclass
class JobReportRow:
    job: JobPosting
    company: Company
    evaluation: Evaluation | None
    applied_on: dt.date | None = None
    age_days: int = 0  # since it was published, or first seen when the board gives no date
    # The day it was last on its board, when the latest crawl couldn't confirm it (the board
    # failed); None when it did. An unreachable board closes nothing, so its postings linger.
    unconfirmed_since: dt.date | None = None
    # Every application sent to this company, whichever posting it was for.
    company_applications: list[Application] = field(default_factory=list)
    # Whether the candidate would want the role; None when unjudged (no work_interests in the
    # profile, never shortlisted, or the check hasn't run yet).
    interest: InterestJudgment | None = None


@dataclass
class ApplicationRow:
    """One of the candidate's applications and where that posting stands now."""

    application: Application
    job: JobPosting | None
    standing: str
    # Days since applying, while the status is still "applied" (no reply yet); None otherwise.
    days_waiting: int | None = None
    # How old the posting was when applied to; None when the board gave no publication date.
    posting_age_days: int | None = None


@dataclass
class PausedRow:
    """A company paused in the applications file, and how many of its shortlisted roles it holds back."""

    pause: Pause
    held_back: int


@dataclass
class PassedRow:
    """A posting the candidate passed on that would otherwise be on the shortlist."""

    passed: Pass
    job: JobPosting
    company: Company


@dataclass
class PoolStats:
    """The current state of every active posting at an active company, computed at report time —
    as opposed to a run's own work (CrawlRunStats, EvaluateStats.new_verdict_counts). The three
    groups partition the pool: factually rejected, evaluated, awaiting evaluation."""

    active_postings: int = 0
    factually_rejected: int = 0
    evaluated: int = 0
    awaiting_evaluation: int = 0
    verdict_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class ReportData:
    generated_at: str
    crawl_stats: CrawlRunStats | None
    evaluate_stats: EvaluateStats | None
    estimated_cost_usd: float | None
    best_bets: list[JobReportRow]
    growth_bets: list[JobReportRow]
    attractive_stretches: list[JobReportRow]
    all_evaluated: list[JobReportRow]
    pool: PoolStats
    applications: list[ApplicationRow] = field(default_factory=list)
    paused: list[PausedRow] = field(default_factory=list)
    passed: list[PassedRow] = field(default_factory=list)
    # The few Best Bets to act on first, a subset of best_bets (see _apply_next).
    apply_next: list[JobReportRow] = field(default_factory=list)


# The ranking groups, most to least preferred. strong_match and plausible_match rank together: the
# line between them is the label a re-run resamples most often (measured 2026-11-05: in 40
# shortlisted postings run three times each, it was the only label that differed in 15 of the 40
# run pairs whose tier differed), so rows within a group are ordered by their requirement evidence
# instead. A below-level match ranks with the at-level ones, as it tiers with them: it used to sort
# last, which put a week-old strong match under listings most of a year old. Any (verdict, scope_fit)
# combination the prompt's own verdict definitions rule out (e.g. strong_match + two_plus_steps_up)
# still gets a group here defensively, so a schema-contract slip surfaces in a sane place in the
# ordering rather than crashing or silently sorting first.
_MATCH = (Verdict.STRONG_MATCH, Verdict.PLAUSIBLE_MATCH)
_RANKING_GROUPS: list[tuple[tuple[Verdict, ...], tuple[ScopeFit, ...]]] = [
    (_MATCH, (ScopeFit.AT_LEVEL, ScopeFit.BELOW_LEVEL)),
    (_MATCH, (ScopeFit.ONE_STEP_UP,)),
    ((Verdict.BORDERLINE,), (ScopeFit.ONE_STEP_UP,)),
    ((Verdict.BORDERLINE,), (ScopeFit.TWO_PLUS_STEPS_UP,)),
]


def _ranking_group(evaluation: Evaluation) -> int:
    for group, (verdicts, scope_fits) in enumerate(_RANKING_GROUPS, 1):
        if evaluation.verdict in verdicts and evaluation.scope_fit in scope_fits:
            return group
    return len(_RANKING_GROUPS) + 1


def _still_passes_factual_filters(row: JobReportRow, settings: Settings) -> bool:
    """Evaluations are cached by description text, so a verdict can outlive the facts it was made
    under (a posting reclassified as hybrid, a salary edited below the minimum, a company later
    confirmed as consulting). Re-check those facts at report time rather than trust the verdict —
    except for the candidate's own manual verdict overrides, which deliberately bypass them."""
    if row.evaluation is not None and row.evaluation.model_name == "manual_override":
        return True
    return apply_factual_filters(row.job, row.company, settings.min_base_salary).passed


def settle_scope(evaluation: Evaluation) -> Evaluation:
    """Draw the at_level / one_step_up line from the evaluation's own structured requirement
    evidence instead of its one-word label, which is sampled and flips. Observed: a
    Software Engineer II posting, evaluated on consecutive days with the same evidence — no central
    requirement undemonstrated, specialist tenure not applicable, no staff signals — was labelled
    one_step_up, then at_level: Growth Bet one day, Best Bet the next.

    Raised to at_level only on clean evidence: no central requirement not_demonstrated, specialist
    tenure meets or not applicable, no hidden staff signals. Lowered to one_step_up when a central
    requirement is not_demonstrated or specialist tenure is insufficient (a strong_match then caps
    at plausible_match — strong_match requires at_level). The staff-signal list is loose (it has
    held "we do not have a QA team"), so it can block a raise but never forces a drop. Other
    labels, and evaluations without central requirement evidence, are left as the model gave them."""
    if evaluation.scope_fit not in (ScopeFit.AT_LEVEL, ScopeFit.ONE_STEP_UP):
        return evaluation
    central = [
        item
        for item in evaluation.requirement_evidence
        if item.importance == RequirementImportance.CENTRAL
    ]
    if not central:
        return evaluation
    tenure = evaluation.specialist_tenure_assessment.classification
    gap = any(
        item.evidence_classification == EvidenceClassification.NOT_DEMONSTRATED for item in central
    )
    if gap or tenure == SpecialistTenureClassification.INSUFFICIENT:
        verdict = (
            Verdict.PLAUSIBLE_MATCH
            if evaluation.verdict == Verdict.STRONG_MATCH
            else evaluation.verdict
        )
        return replace(evaluation, scope_fit=ScopeFit.ONE_STEP_UP, verdict=verdict)
    clean_tenure = tenure in (
        SpecialistTenureClassification.MEETS,
        SpecialistTenureClassification.NOT_APPLICABLE,
    )
    if clean_tenure and not evaluation.hidden_staff_signals:
        return replace(evaluation, scope_fit=ScopeFit.AT_LEVEL)
    return evaluation


def _missing_requirements(evaluation: Evaluation) -> int:
    """Required qualifications the candidate essentially lacks: stated as required or strongly
    implied, with evidence only weakly inferred or not demonstrated — whatever importance the model
    gave them. Observed: one posting's "experience shipping web apps using declarative UI frameworks
    like React or Vue", filed as a secondary, weakly inferred requirement of a plausible_match at
    level, made a Best Bet of a frontend stretch."""
    return sum(
        1
        for item in evaluation.requirement_evidence
        if item.stated_as in (RequirementStrength.REQUIRED, RequirementStrength.STRONGLY_IMPLIED)
        and item.evidence_classification
        in (EvidenceClassification.WEAKLY_INFERRED, EvidenceClassification.NOT_DEMONSTRATED)
    )


def _central_transferable_count(evaluation: Evaluation) -> int:
    return sum(
        1
        for item in evaluation.requirement_evidence
        if item.importance == RequirementImportance.CENTRAL
        and item.evidence_classification == EvidenceClassification.CREDIBLY_TRANSFERABLE
    )


def _tier_gaps(evaluation: Evaluation) -> int:
    """What a match's tier counts against it: required qualifications missing, plus central
    requirements met only by transfer. A transfer can be real (REST APIs for a GraphQL API layer)
    and still lose the role, to the applicants who have done the thing itself. Measured 2026-12-11:
    counting missing items alone left 31 Best Bets, among them a Node.js team and a role centred on
    Kubernetes, neither of which the candidate had worked in; counting both left 13."""
    return _missing_requirements(evaluation) + _central_transferable_count(evaluation)


# Below this a match can't pass Attractive Stretches: a posting that states no requirements has none
# missing, so its evidence reads as perfect. Observed: a posting holding only a company blurb came
# out a Best Bet. Its 12 runs gave 0.30-0.35; all 639 other matches stored by 2026-12-22, 0.50 up.
_MIN_MATCH_CONFIDENCE = 0.5


def _section_from_verdict(evaluation: Evaluation | None) -> str:
    """Which of the four report sections a row belongs in, before the work-fit cap. Decoupled from _ranking_group: e.g. a
    borderline verdict lands in "attractive_stretches" regardless of exactly which scope_fit it
    carries, since that's the section's whole purpose — group number only orders rows within it.

    worth_applying is the gate for that section specifically: verdict=borderline alone doesn't
    mean "genuine stretch" — the model can also reach for it on a role that's really just not
    attainable (central requirements in a technology/domain/scale never demonstrated) without
    formally calling it a reject. Observed live: a role requiring Rust/Kafka/Kubernetes-as-core
    systems the candidate has never touched landed in Attractive Stretches purely because the
    verdict happened to be "borderline" rather than "reject" — worth_applying=False routes those
    to rejected_or_unverified instead, regardless of the nominal verdict/scope_fit label."""
    if evaluation is None or evaluation.verdict == Verdict.REJECT:
        return "rejected_or_unverified"
    # Enforced here rather than trusted to the verdict: hours that fail the profile's working-hours
    # filter fail a hard filter — observed live, a posting "ideally" wanting hours the filter rules
    # out came out a strong-match Best Bet.
    if evaluation.working_hours_fit is not None and evaluation.working_hours_fit.disqualifies:
        return "rejected_or_unverified"
    # Likewise more frontend than the profile accepts: without professional React or Angular
    # experience, the backend half fitting doesn't win the role (Sonnet 5.5 made a Growth Bet of a
    # Senior Full-Stack role whose work was half React features).
    if evaluation.frontend_fit is not None and evaluation.frontend_fit.disqualifies:
        return "rejected_or_unverified"
    if (
        evaluation.verdict in (Verdict.STRONG_MATCH, Verdict.PLAUSIBLE_MATCH)
        and evaluation.confidence >= _MIN_MATCH_CONFIDENCE
    ):
        # The tiers split on what the candidate lacks (_tier_gaps), read from the
        # requirement-by-requirement evidence, not the one-word verdict alone: Sonnet 5.5 called far
        # more postings plausible matches than Sonnet 5 had (Best Bets went from 23 to 61, too many
        # to choose from). Nor do strong and plausible split a tier any more: a separate Good Fits
        # tier for plausible matches swapped rows with Best Bets on a re-run of the same posting
        # (see _RANKING_GROUPS).
        gaps = _tier_gaps(evaluation)
        # A below-Senior title tiers like an at-level one: with pay passing the candidate's floor
        # and the work in lane, it is among the most gettable applications (a mid-level band can
        # reach well past a weaker company's Senior one). It once sat in Attractive Stretches as
        # "underusing" the candidate, out of sight of the sections applied from; the report flags
        # the level instead.
        if evaluation.scope_fit in (ScopeFit.AT_LEVEL, ScopeFit.BELOW_LEVEL):
            if gaps == 0:
                return "best_bets"
            return "growth_bets" if gaps == 1 else "attractive_stretches"
        if (
            evaluation.scope_fit == ScopeFit.ONE_STEP_UP
            and evaluation.verdict == Verdict.PLAUSIBLE_MATCH
        ):
            return "growth_bets" if gaps <= 1 else "attractive_stretches"
    if not evaluation.worth_applying:
        return "rejected_or_unverified"
    # Anything else attractive-but-unconfident (borderline at any scope_fit, or a
    # verdict/scope_fit combination the prompt's own rules shouldn't produce) is a stretch.
    return "attractive_stretches"


_SHORTLIST = ("best_bets", "growth_bets", "attractive_stretches")
# Day-to-day work outside the candidate's lane caps the tier, however clean the qualifications list
# reads. Observed: a JavaScript tooling team came out a plausible match because its list
# accepted C#.
_WORK_FIT_CAP = {WorkFit.PARTLY_OUTSIDE: "growth_bets", WorkFit.OUTSIDE: "attractive_stretches"}


def _report_section(evaluation: Evaluation | None) -> str:
    """The report section a row belongs in: the verdict and evidence decide it, then the role's
    day-to-day work (``work_fit``) can only push it down."""
    section = _section_from_verdict(evaluation)
    cap = (
        _WORK_FIT_CAP.get(evaluation.work_fit)
        if evaluation is not None and evaluation.work_fit
        else None
    )
    if cap is not None and section in _SHORTLIST:
        return max(section, cap, key=_SHORTLIST.index)
    return section


def shortlist_section(evaluation: Evaluation) -> str:
    """The report section an evaluation lands in, its scope settled as the report settles it: one
    of best_bets, growth_bets, attractive_stretches, or rejected_or_unverified."""
    return _report_section(settle_scope(evaluation))


def _central_directly_demonstrated_count(evaluation: Evaluation) -> int:
    return sum(
        1
        for item in evaluation.requirement_evidence
        if item.importance == RequirementImportance.CENTRAL
        and item.evidence_classification == EvidenceClassification.DIRECTLY_DEMONSTRATED
    )


@dataclass(frozen=True)
class EvidenceCounts:
    """The requirement evidence a shortlist row ranks on within its ranking group (see _rank_key),
    for the report to show: without it, a row at 78% coverage above one at 88% looks misordered."""

    required_missing: int
    central: int
    central_transferable: int
    central_direct: int


def evidence_counts(evaluation: Evaluation) -> EvidenceCounts:
    return EvidenceCounts(
        required_missing=_missing_requirements(evaluation),
        central=sum(
            1
            for item in evaluation.requirement_evidence
            if item.importance == RequirementImportance.CENTRAL
        ),
        central_transferable=_central_transferable_count(evaluation),
        central_direct=_central_directly_demonstrated_count(evaluation),
    )


def _clamped_compensation_score(job: JobPosting, settings: Settings) -> float:
    """Compensation is primarily a hard gate (jobscan.filters); here it only breaks ties between
    similarly-credible roles, clamped so an elite outlier salary can't out-rank a role the
    candidate is more credibly positioned to actually win."""
    candidates = [
        v
        for v in (
            annualize(job.salary_min, job.salary_period),
            annualize(job.salary_max, job.salary_period),
        )
        if v is not None
    ]
    if not candidates:
        return 0.0
    midpoint = sum(candidates) / len(candidates)
    clamp_ceiling = settings.min_base_salary * 1.2
    return min(midpoint, clamp_ceiling)


def _freshness_epoch(job: JobPosting) -> float:
    moment = job.published_at or job.first_seen_at
    return moment.timestamp() if moment else 0.0


def _age_days(job: JobPosting, today: dt.date) -> int:
    moment = job.published_at or job.first_seen_at
    return max(0, (today - moment.astimezone(SEATTLE_TZ).date()).days)


_FRESH_DAYS = 14
_AGING_DAYS = 60


def _age_band(age_days: int) -> int:
    """0 for a posting up to two weeks old, 1 up to two months, 2 beyond (often an evergreen
    listing). Bands, so a day or two either way doesn't outrank the evidence."""
    if age_days <= _FRESH_DAYS:
        return 0
    return 1 if age_days <= _AGING_DAYS else 2


def _rank_key(row: JobReportRow, settings: Settings) -> tuple:
    """Age outranks coverage because coverage is too noisy to order a tier by. Measured 2026-12-22:
    re-judging an unchanged description under another rubric version moved it by a median of 3
    points, and a quarter of the time by 6 or more (514 pairs), while 13 of the 15 Best Bets sat
    between 80 and 88. The counts above it are what the tiers are drawn from; within Best Bets both
    are zero, so there the newest come first."""
    ev = row.evaluation
    assert ev is not None
    return (
        _ranking_group(ev),
        _missing_requirements(ev),
        _central_transferable_count(ev),
        _age_band(row.age_days),
        -ev.evidence_coverage_percent,
        -_central_directly_demonstrated_count(ev),
        len(ev.required_gaps),
        -_clamped_compensation_score(row.job, settings),
        -_freshness_epoch(row.job),
    )


_APPLY_NEXT_COUNT = 5
_RECENT_APPLICATION_DAYS = 30


# Apply next takes the roles the candidate would most want first. An unjudged role counts as an
# ordinary one, and a subject they dislike or rule out is left to the Best Bets section.
_INTEREST_ORDER = (Interest.LOVE, Interest.LIKE, Interest.PASSABLE)


def _apply_next(best_bets: list[JobReportRow], today: dt.date) -> list[JobReportRow]:
    """The first few Best Bets, the most wanted first and otherwise in rank order: one per company,
    leaving out companies applied to in the last month. A list short enough to finish: of the 61
    postings that were Best Bets in some report between 2026-10-28 and 2026-12-18, 15 had closed by
    the end of it. Every Best Bet is one the candidate could get, so here what they want decides."""

    def interest(row: JobReportRow) -> Interest:
        return row.interest.interest if row.interest else Interest.PASSABLE

    wanted = [row for row in best_bets if interest(row) in _INTEREST_ORDER]
    wanted.sort(key=lambda row: _INTEREST_ORDER.index(interest(row)))
    chosen: list[JobReportRow] = []
    companies: set[int | None] = set()
    for row in wanted:
        recent = any(
            (today - a.applied_on).days <= _RECENT_APPLICATION_DAYS
            for a in row.company_applications
        )
        if recent or row.company.id in companies:
            continue
        companies.add(row.company.id)
        chosen.append(row)
        if len(chosen) == _APPLY_NEXT_COUNT:
            break
    return chosen


_SECTION_LABELS = {
    "best_bets": "Best Bet",
    "growth_bets": "Growth Bet",
    "attractive_stretches": "Attractive Stretch",
}


def _application_standing(db: Database, job: JobPosting | None, settings: Settings) -> str:
    if job is None:
        return "Not tracked (posting never crawled)"
    if job.closed_at is not None:
        return f"Closed {job.closed_at.date().isoformat()}"
    company = db.get_company(job.company_id)
    if company is None or not company.active:
        return "Company no longer searched"
    facts = apply_factual_filters(job, company, settings.min_base_salary)
    if not facts.passed:
        return f"Filtered out ({facts.reason})"
    evaluation = db.get_evaluation_for_job(job.id)
    if evaluation is None:
        return "Not evaluated yet"
    evaluation = settle_scope(evaluation)
    section = _report_section(evaluation)
    if section in _SECTION_LABELS:
        return _SECTION_LABELS[section]
    return f"Rejected — {declined_reason(evaluation)}"


def is_declined(evaluation: Evaluation) -> bool:
    """Evaluated but in no shortlist section — rejected, judged not worth applying, or failing a
    rule code enforces over the verdict (see _report_section)."""
    return _report_section(evaluation) == "rejected_or_unverified"


def declined_reason(evaluation: Evaluation) -> str:
    if (
        evaluation.verdict != Verdict.REJECT
        and evaluation.working_hours_fit is not None
        and evaluation.working_hours_fit.disqualifies
    ):
        return f'working hours fail the hours filter: "{evaluation.working_hours_quote}"'
    if (
        evaluation.verdict != Verdict.REJECT
        and evaluation.frontend_fit is not None
        and evaluation.frontend_fit.disqualifies
    ):
        return f"more frontend work than your profile accepts: {evaluation.day_to_day_work}"
    return evaluation.primary_rejection_reason or "no reason recorded"


def _application_rows(
    db: Database, applications: list[Application], settings: Settings, today: dt.date
) -> list[ApplicationRow]:
    job_ids = {normalize_url(url): job_id for job_id, url in db.list_job_posting_urls()}
    rows = []
    for application in sorted(applications, key=lambda a: a.applied_on):
        job_id = job_ids.get(normalize_url(application.url))
        job = db.get_job(job_id) if job_id is not None else None
        waiting = (today - application.applied_on).days if application.status == "applied" else None
        posting_age = (
            _age_days(job, application.applied_on) if job is not None and job.published_at else None
        )
        standing = _application_standing(db, job, settings)
        rows.append(ApplicationRow(application, job, standing, waiting, posting_age))
    return rows


def assemble_report_data(
    db: Database,
    settings: Settings,
    crawl_stats: CrawlRunStats | None = None,
    evaluate_stats: EvaluateStats | None = None,
) -> ReportData:
    applications = load_applications(settings.applications_path)
    applied_on = {normalize_url(a.url): a.applied_on for a in applications}
    applications_by_company: dict[str, list[Application]] = {}
    for application in applications:
        applications_by_company.setdefault(application.company.casefold(), []).append(application)
    today = now_seattle().date()
    rows: list[JobReportRow] = []
    for job in db.get_active_jobs():
        company = db.get_company(job.company_id)
        if company is None or not company.active:
            continue
        evaluation = db.get_evaluation_for_job(job.id)
        if evaluation is not None:
            evaluation = settle_scope(evaluation)
        rows.append(
            JobReportRow(
                job=job,
                company=company,
                evaluation=evaluation,
                applied_on=applied_on.get(normalize_url(job.posting_url))
                if job.posting_url
                else None,
                age_days=_age_days(job, today),
                unconfirmed_since=job.last_seen_at.date()  # UTC, like the first-seen date beside it
                if crawl_stats is not None and job.last_seen_at < crawl_stats.started_at
                else None,
                company_applications=applications_by_company.get(company.name.casefold(), []),
                interest=db.get_interest(job.id),
            )
        )

    # A posting already applied to leaves the shortlist — the Applications table shows where it
    # stands — so the sections hold only what still needs a decision. So does one at a company
    # paused until a later date (e.g. a limit on how often you can apply); it is still crawled and
    # evaluated, and returns on that date. One the candidate passed on leaves for good.
    pauses = load_pauses(settings.applications_path)
    passes = {normalize_url(p.url): p for p in load_passes(settings.applications_path)}
    passed_rows: list[PassedRow] = []
    held_back: dict[str, int] = {}
    sections: dict[str, list[JobReportRow]] = {
        "best_bets": [],
        "growth_bets": [],
        "attractive_stretches": [],
    }
    for row in rows:
        section = _report_section(row.evaluation)
        if (
            section in sections
            and row.applied_on is None
            and _still_passes_factual_filters(row, settings)
        ):
            passed = passes.get(normalize_url(row.job.posting_url)) if row.job.posting_url else None
            if passed is not None:
                passed_rows.append(PassedRow(passed, row.job, row.company))
                continue
            pause = next((p for p in pauses if p.holds(row.company.name, today)), None)
            if pause is not None:
                held_back[pause.company] = held_back.get(pause.company, 0) + 1
                continue
            sections[section].append(row)

    for section_rows in sections.values():
        section_rows.sort(key=lambda r: _rank_key(r, settings))

    evaluated = [r for r in rows if r.evaluation is not None]
    pool = PoolStats(active_postings=len(rows))
    for row in rows:
        if not _still_passes_factual_filters(row, settings):
            pool.factually_rejected += 1
        elif row.evaluation is None:
            pool.awaiting_evaluation += 1
        else:
            pool.evaluated += 1
            verdict = row.evaluation.verdict.value
            pool.verdict_counts[verdict] = pool.verdict_counts.get(verdict, 0) + 1

    estimated_cost = evaluate_stats.estimated_cost_usd(settings) if evaluate_stats else None

    return ReportData(
        generated_at=now_seattle().isoformat(),
        crawl_stats=crawl_stats,
        evaluate_stats=evaluate_stats,
        estimated_cost_usd=estimated_cost,
        best_bets=sections["best_bets"],
        growth_bets=sections["growth_bets"],
        attractive_stretches=sections["attractive_stretches"],
        all_evaluated=evaluated,
        pool=pool,
        applications=_application_rows(db, applications, settings, today),
        paused=[PausedRow(p, held_back.get(p.company, 0)) for p in pauses if today < p.until],
        passed=passed_rows,
        apply_next=_apply_next(sections["best_bets"], today),
    )
