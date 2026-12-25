"""Evaluation orchestration: safe factual filters, then (for unknown companies) one cached
company-classification call, then one cached-by-description-hash job evaluation call, and last, for
what that shortlists, one call on whether the candidate would want the role.

Manual overrides always win: a job-level "verdict" override or a company-level "classification"
override short-circuits the automated pipeline for that entity.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

from jobscan.config import Settings
from jobscan.db import Database
from jobscan.filters import FilterReason, apply_factual_filters
from jobscan.http_client import make_client
from jobscan.llm.batch import MessageBatcher
from jobscan.llm.client import AnthropicClient, LlmCallError, StructuredResult
from jobscan.llm.company_eval import classify_company, fetch_homepage_text
from jobscan.llm.interest import judge_interest
from jobscan.llm.job_eval import evaluate_job
from jobscan.llm.prompts import (
    evaluation_rubric_version,
    interest_input_hash,
    render_interests,
    render_profile_text,
    triage_rubric_version,
)
from jobscan.llm.schemas import TriageResult
from jobscan.llm.triage import skip_is_substantiated, triage_job
from jobscan.logging_setup import get_logger, log_extra
from jobscan.models import (
    ClassificationSource,
    Company,
    CompanyClassification,
    EvaluateStats,
    Evaluation,
    FilterLogEntry,
    InterestJudgment,
    JobPosting,
    ScopeFit,
    SpecialistTenureAssessment,
    SpecialistTenureClassification,
    Verdict,
)
from jobscan.normalize import compute_details_hash
from jobscan.profile import CandidateProfile, load_profile
from jobscan.reports.data import shortlist_section

logger = get_logger("evaluate")


def _now() -> datetime:
    return datetime.now(UTC)


# The model can't be made to sample deterministically (temperature is deprecated for it), so a
# posting judged once can be dropped by one unlucky sample of a label that sits right on the
# shortlist line. Two such near-misses get one more evaluation, keeping the more favourable:
# - a borderline judged not worth applying. Observed: the same posting, same rubric,
#   came back not-worth-applying twice and worth-applying once in three runs.
# - an attractive verdict taken off the shortlist only by the frontend-share or working-hours gate
#   (see reports.data._section_from_verdict). Measured 2026-11-05: re-running 40 shortlisted
#   postings three times each, the frontend gate rejected a run of three whose other runs were
#   shortlisted, with no second look.
# A clear reject (a failed hard filter, a missing required skill) gets none.
_VERDICT_RANK = {
    Verdict.REJECT: 0,
    Verdict.BORDERLINE: 1,
    Verdict.PLAUSIBLE_MATCH: 2,
    Verdict.STRONG_MATCH: 3,
}
_SECTION_RANK = {
    "rejected_or_unverified": 0,
    "attractive_stretches": 1,
    "growth_bets": 2,
    "best_bets": 3,
}


def _is_near_miss(evaluation: Evaluation) -> bool:
    if shortlist_section(evaluation) != "rejected_or_unverified":
        return False
    if evaluation.verdict == Verdict.BORDERLINE and not evaluation.worth_applying:
        return True
    # None means "not assessed", which no gate rejects.
    ungated = replace(evaluation, frontend_fit=None, working_hours_fit=None)
    return shortlist_section(ungated) != "rejected_or_unverified"


def _favourability(evaluation: Evaluation) -> tuple:
    return (
        _SECTION_RANK[shortlist_section(evaluation)],
        evaluation.verdict != Verdict.REJECT and evaluation.worth_applying,
        _VERDICT_RANK[evaluation.verdict],
        evaluation.evidence_coverage_percent,
    )


def _same_verdict(current: Evaluation | None, cached: Evaluation) -> bool:
    """Whether ``current`` already is ``cached`` or a copy of it — copies keep the original's
    timestamp, so a verdict shared by postings with the same text isn't copied again every run."""
    return (
        current is not None
        and current.created_at == cached.created_at
        and current.model_name == cached.model_name
    )


def _count_tokens(stats: EvaluateStats, evaluation: Evaluation) -> None:
    stats.input_tokens += evaluation.input_tokens or 0
    stats.output_tokens += evaluation.output_tokens or 0
    stats.cache_creation_input_tokens += evaluation.cache_creation_input_tokens or 0
    stats.cache_read_input_tokens += evaluation.cache_read_input_tokens or 0


# Placeholder confidence for a triage-skip pseudo-evaluation: the triage prompt only skips when it
# professes confidence the posting is a clear reject, but it doesn't produce its own confidence
# score, so this reflects that framing rather than a real measured value.
_TRIAGE_SKIP_CONFIDENCE = 0.9


def _build_triage_skip_evaluation(
    job: JobPosting, company: Company, triage: TriageResult, triage_model: str, rubric: str
) -> Evaluation:
    """A lightweight stand-in Evaluation for a posting the cheap triage screened out before the
    expensive full evaluation ran — cached the same way a real evaluation would be (by job_id +
    description_hash), so it isn't re-triaged every run, and clearly distinguishable via
    model_name from a real full evaluation."""
    reason = triage.reason
    return Evaluation(
        job_id=job.id,
        description_hash=job.description_hash,
        verdict=Verdict.REJECT,
        confidence=_TRIAGE_SKIP_CONFIDENCE,
        scope_fit=ScopeFit.NOT_ASSESSED,
        evidence_coverage_percent=0,
        specialist_tenure_assessment=SpecialistTenureAssessment(
            classification=SpecialistTenureClassification.NOT_APPLICABLE,
            specialty="",
            explanation="Screened out by the cheap triage pass before a full evaluation ran.",
        ),
        requirement_evidence=[],
        growth_dimensions=[],
        hidden_staff_signals=[],
        compensation_assessment="not independently assessed (screened out by triage)",
        remote_employment_verification="not independently assessed (screened out by triage)",
        required_matches=[],
        required_gaps=[reason],
        preferred_only_gaps=[],
        minor_caveats=[],
        # The category and the posting's own words the skip was substantiated by — so an audit of
        # "why was this screened out?" always has the quote, not just the model's summary.
        evidence=[f'{triage.disqualifier}: "{triage.disqualifier_quote}"'],
        credibility_assessment=reason,
        why_this_is_or_is_not_gettable=f"Not gettable as described: {reason}",
        is_product_company=company.classification == CompanyClassification.PRODUCT,
        primary_rejection_reason=reason,
        worth_applying=False,
        model_name=f"triage:{triage_model}",
        created_at=_now(),
        rubric_version=rubric,
        details_hash=compute_details_hash(job),
    )


def _manual_override_evaluation(job: JobPosting, company: Company, verdict: Verdict) -> Evaluation:
    """The candidate's own verdict on a posting, stored like an evaluation so the report treats
    it uniformly; it bypasses the factual filters and every LLM call."""
    return Evaluation(
        job_id=job.id,
        description_hash=job.description_hash,
        verdict=verdict,
        confidence=1.0,
        scope_fit=ScopeFit.AT_LEVEL,
        evidence_coverage_percent=100,
        specialist_tenure_assessment=SpecialistTenureAssessment(
            classification=SpecialistTenureClassification.NOT_APPLICABLE,
            specialty="",
            explanation="Manually overridden by candidate; not LLM-assessed.",
        ),
        requirement_evidence=[],
        growth_dimensions=[],
        hidden_staff_signals=[],
        compensation_assessment="manual override",
        remote_employment_verification="manual override",
        required_matches=[],
        required_gaps=[],
        preferred_only_gaps=[],
        minor_caveats=[],
        evidence=["manually overridden"],
        credibility_assessment="Manually overridden by candidate.",
        why_this_is_or_is_not_gettable="Manually overridden by candidate.",
        is_product_company=company.classification == CompanyClassification.PRODUCT,
        primary_rejection_reason=None,
        worth_applying=True,
        model_name="manual_override",
        created_at=_now(),
        details_hash=compute_details_hash(job),
    )


@dataclass
class _Screening:
    """What the LLM calls for one posting produced. Made in a worker thread, recorded on the main
    thread — the Database is one SQLite connection."""

    job: JobPosting
    company: Company
    triage: TriageResult | None = None
    triage_tokens: tuple[int, int, int, int] = (0, 0, 0, 0)
    triage_error: str | None = None
    triage_overruled: bool = False
    # A substantiated triage skip, stored in place of a full evaluation.
    skip: Evaluation | None = None
    # Every full evaluation made (two for a near-miss's second look) and the one kept.
    evaluations: list[Evaluation] = field(default_factory=list)
    chosen: Evaluation | None = None
    error: str | None = None
    second_look_error: str | None = None


def _screen(
    job: JobPosting,
    company: Company,
    profile: CandidateProfile,
    profile_text: str,
    client: AnthropicClient,
    triage_client: AnthropicClient | None,
    settings: Settings,
    full_rubric: str,
    triage_rubric: str,
) -> _Screening:
    """The LLM calls for one posting: triage, then — unless triage substantiates a skip — the full
    evaluation, and a second look for a near-miss. Touches no database, so it's safe to run in a
    worker thread."""
    outcome = _Screening(job, company)
    if triage_client is not None:
        try:
            result, t_in, t_out, t_cache_w, t_cache_r = triage_job(
                triage_client, profile_text, company, job
            )
        except LlmCallError as exc:
            # A failed triage call is not evidence of a safe reject — go on to the full evaluation
            # rather than risk silently dropping a real opportunity.
            outcome.triage_error = str(exc)
        else:
            outcome.triage, outcome.triage_tokens = result, (t_in, t_out, t_cache_w, t_cache_r)
            if result.skip_full_evaluation:
                if skip_is_substantiated(
                    result,
                    job,
                    settings.candidate_state,
                    settings.candidate_state_name,
                    settings.candidate_time_zone,
                    settings.candidate_excluded_time_zones,
                ):
                    outcome.skip = _build_triage_skip_evaluation(
                        job, company, result, triage_client.model, triage_rubric
                    )
                    return outcome
                outcome.triage_overruled = True

    try:
        evaluation = replace(
            evaluate_job(client, profile, company, job), rubric_version=full_rubric
        )
    except LlmCallError as exc:
        outcome.error = str(exc)
        return outcome
    outcome.evaluations.append(evaluation)
    if _is_near_miss(evaluation):
        try:
            second = replace(
                evaluate_job(client, profile, company, job), rubric_version=full_rubric
            )
        except LlmCallError as exc:
            outcome.second_look_error = str(exc)
        else:
            outcome.evaluations.append(second)
            if _favourability(second) > _favourability(evaluation):
                evaluation = second
    outcome.chosen = evaluation
    return outcome


def _run_calls[R](
    pending: list[tuple[JobPosting, Company]],
    call: Callable[[JobPosting, Company], R],
    record: Callable[[R], None],
    workers: int,
    batcher: MessageBatcher | None,
) -> None:
    """Make each pending posting's LLM calls in a worker thread, and ``record`` each result on this
    one (all database work stays here)."""
    if not pending:
        return
    if batcher is not None:
        _run_in_batches(pending, call, record, batcher)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(call, job, company) for job, company in pending]
        for future in as_completed(futures):
            record(future.result())


def _run_in_batches[R](
    pending: list[tuple[JobPosting, Company]],
    call: Callable[[JobPosting, Company], R],
    record: Callable[[R], None],
    batcher: MessageBatcher,
) -> None:
    """Every pending posting in a thread of its own, so that each round of calls — triage, full
    evaluations, second looks — goes out as one batch (see jobscan.llm.batch). Results are
    recorded as their postings finish. An interruption cancels the batch in flight: what was
    recorded stays saved, and the rest stays awaiting evaluation."""
    batcher.join(len(pending))

    def call_then_leave(job: JobPosting, company: Company) -> R:
        try:
            return call(job, company)
        finally:
            batcher.leave()

    with ThreadPoolExecutor(max_workers=len(pending)) as pool:
        futures = {pool.submit(call_then_leave, job, company) for job, company in pending}
        try:
            while futures:
                # A timeout, so Ctrl+C reaches this thread while a batch runs (up to a day).
                done, futures = wait(futures, timeout=1.0, return_when=FIRST_COMPLETED)
                for future in done:
                    record(future.result())
        except BaseException:
            batcher.cancel()
            raise


def _awaiting_interest(
    db: Database, settings: Settings, interests: str
) -> list[tuple[JobPosting, Company, str]]:
    """Shortlisted postings whose interest is unjudged, or was judged on another input (an edited
    ``work_interests``, a changed posting, another model), each with its input hash."""
    awaiting = []
    for job in db.get_active_jobs():
        company = db.get_company(job.company_id)
        evaluation = db.get_evaluation_for_job(job.id)
        if (
            company is None
            or not company.active
            or evaluation is None
            or shortlist_section(evaluation) == "rejected_or_unverified"
        ):
            continue
        if (
            evaluation.model_name != "manual_override"
            and not apply_factual_filters(job, company, settings.min_base_salary).passed
        ):
            continue
        input_hash = interest_input_hash(
            interests,
            company,
            job,
            settings.anthropic_model,
            settings.anthropic_thinking,
            settings.anthropic_effort,
        )
        current = db.get_interest(job.id)
        if current is None or current.input_hash != input_hash:
            awaiting.append((job, company, input_hash))
    return awaiting


def _judge_interests(
    db: Database,
    settings: Settings,
    interests: str,
    client: AnthropicClient | None,
    stats: EvaluateStats,
    workers: int,
    batcher: MessageBatcher | None,
    limit: int | None,
) -> None:
    """Judge how much the candidate would want each shortlisted role, by the profile's
    ``work_interests``. Runs last, once this run's shortlist is settled. Uses the main model: on 117
    shortlisted postings run twice each (2026-12-25), Sonnet 5.6 gave 110 the same level both times
    and Haiku 5.5 96, at under a cent a call."""
    awaiting = _awaiting_interest(db, settings, interests)
    if client is None:
        stats.interests_unjudged = len(awaiting)
        return
    if limit is not None:
        made = stats.sent_to_llm + stats.companies_classified + stats.triaged
        awaiting = awaiting[: max(0, limit - made)]
    hashes = {job.id: input_hash for job, _, input_hash in awaiting}

    def judge(
        job: JobPosting, company: Company
    ) -> tuple[InterestJudgment, StructuredResult] | None:
        try:
            return judge_interest(client, interests, company, job, hashes[job.id])
        except LlmCallError as exc:
            # The role stays on the shortlist, unjudged; the next run tries again.
            logger.warning(
                "interest check failed",
                extra=log_extra(job_id=job.id, title=job.title, error=str(exc)),
            )
            return None

    def record(judged: tuple[InterestJudgment, StructuredResult] | None) -> None:
        if judged is None:
            return
        judgment, result = judged
        db.save_interest(judgment)
        stats.interests_judged += 1
        stats.input_tokens += result.input_tokens
        stats.output_tokens += result.output_tokens
        stats.cache_creation_input_tokens += result.cache_creation_input_tokens
        stats.cache_read_input_tokens += result.cache_read_input_tokens

    _run_calls([(job, company) for job, company, _ in awaiting], judge, record, workers, batcher)


def evaluate_all(
    db: Database,
    settings: Settings,
    client: AnthropicClient | None = None,
    triage_client: AnthropicClient | None = None,
    limit: int | None = None,
    refresh_stale: bool = False,
    dry_run: bool = False,
    batch: bool = False,
    batcher: MessageBatcher | None = None,
) -> EvaluateStats:
    """``limit``, if set, caps the number of real LLM calls (job evaluations, company
    classifications, triage screens and interest checks) made in this run — factual filtering and
    cache hits are free and unaffected. Useful for bounding spend on a single invocation. With a limit, postings
    are screened one at a time, so the cap is exact; without one, ``settings.evaluate_workers``
    make their LLM calls in parallel (all database work stays on this thread).

    ``refresh_stale`` re-screens postings whose cached verdict was made under a different rubric
    (the prompt, schema, candidate profile or model behind that kind of verdict — see
    ``evaluation_rubric_version`` / ``triage_rubric_version``) instead of reusing it.
    Off by default because it spends money: a rubric change otherwise only reaches new or changed
    postings. Without an API key it just counts them, as unverified, for a cost estimate.

    ``dry_run`` makes no LLM calls whatever the configuration: postings that would go to the LLM
    are counted as unverified, and the run isn't logged, so a later report still shows the last
    real run. Factual filtering is real and is recorded as usual.

    ``triage_client``, if not overridden, is built from ``settings.triage_model`` when set — a
    cheap first-pass screen (jobscan.llm.triage) that runs before the expensive full evaluation.
    Leave triage_model unset in settings to disable triage entirely.

    ``batch`` sends every LLM call through the Message Batches API at half price
    (jobscan.llm.batch). Each round of calls waits for its batch to end — usually minutes, at most
    a day — and a run takes up to four rounds (triage, full evaluations, second looks, interest
    checks), plus one per company classification. It can't take a ``limit``, which needs calls made
    one at a time. ``batcher`` is for tests; it's normally built from the API key."""
    if batch and limit is not None:
        raise ValueError("a batched run can't take a limit: the cap needs calls made one at a time")
    stats = EvaluateStats()
    run_id = None if dry_run else db.start_evaluation_run(stats)
    profile = load_profile(settings.profile_path)
    profile_text = render_profile_text(profile)
    full_rubric = evaluation_rubric_version(
        profile_text,
        settings.anthropic_model,
        settings.anthropic_thinking,
        settings.anthropic_effort,
    )
    triage_rubric = triage_rubric_version(
        profile_text, settings.triage_model or "", settings.triage_thinking
    )

    if dry_run:
        client = triage_client = None
    if client is None and settings.anthropic_api_key and not dry_run:
        client = AnthropicClient(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            max_retries=settings.anthropic_max_retries,
            timeout_seconds=settings.anthropic_timeout_seconds,
            thinking=settings.anthropic_thinking,
            effort=settings.anthropic_effort,
        )
    if client is None and not dry_run:
        logger.warning(
            "no ANTHROPIC_API_KEY configured — postings will be filtered but not LLM-evaluated"
        )

    if (
        triage_client is None
        and settings.anthropic_api_key
        and settings.triage_model
        and not dry_run
    ):
        triage_client = AnthropicClient(
            api_key=settings.anthropic_api_key,
            model=settings.triage_model,
            max_retries=settings.anthropic_max_retries,
            timeout_seconds=settings.anthropic_timeout_seconds,
            thinking=settings.triage_thinking,
        )
    if triage_client is not None:
        stats.triage_model = triage_client.model

    if not batch or client is None:
        batcher = None
    else:
        if batcher is None:
            batcher = MessageBatcher(
                api_key=settings.anthropic_api_key,
                max_retries=settings.anthropic_max_retries,
                timeout_seconds=settings.anthropic_timeout_seconds,
            )
        client = client.through(batcher)
        if triage_client is not None:
            triage_client = triage_client.through(batcher)
        stats.batched = True

    workers = 1 if limit is not None else max(1, settings.evaluate_workers)
    # Postings waiting for their LLM calls, and later postings with the same description and
    # details, which take a copy of that verdict when it lands — so a role posted twice still costs
    # one evaluation (as the cache gives it when screening runs one at a time). A copy in another
    # location or at another title or salary is judged on its own: see compute_details_hash.
    pending: list[tuple[JobPosting, Company]] = []
    followers: dict[tuple[str, str], list[JobPosting]] = {}
    # Postings whose last full evaluation shortlisted them go straight to a new one: one cheap call
    # must not overrule a careful one. Observed in a refresh: triage dropped such a posting, and
    # asked about it ten more times it kept it every time.
    triage_exempt: set[tuple[str, str]] = set()

    def screen(job: JobPosting, company: Company) -> _Screening:
        assert client is not None
        exempt = (job.description_hash, compute_details_hash(job)) in triage_exempt
        return _screen(
            job,
            company,
            profile,
            profile_text,
            client,
            None if exempt else triage_client,
            settings,
            full_rubric,
            triage_rubric,
        )

    def record(outcome: _Screening) -> None:
        job = outcome.job
        if outcome.triage_error is not None:
            logger.warning(
                "triage call failed — proceeding to full evaluation",
                extra=log_extra(job_id=job.id, title=job.title, error=outcome.triage_error),
            )
        if outcome.triage is not None:
            stats.triaged += 1
            t_in, t_out, t_cache_w, t_cache_r = outcome.triage_tokens
            stats.triage_input_tokens += t_in
            stats.triage_output_tokens += t_out
            stats.triage_cache_creation_input_tokens += t_cache_w
            stats.triage_cache_read_input_tokens += t_cache_r
        if outcome.triage_overruled:
            stats.triage_overruled += 1
            logger.info(
                "triage skip not substantiated by the posting — running the full evaluation",
                extra=log_extra(
                    job_id=job.id,
                    title=job.title,
                    disqualifier=outcome.triage.disqualifier,
                    quote=outcome.triage.disqualifier_quote,
                    reason=outcome.triage.reason,
                ),
            )

        saved: Evaluation | None
        if outcome.skip is not None:
            stats.triage_skipped += 1
            saved = outcome.skip
        else:
            for evaluation in outcome.evaluations:
                _count_tokens(stats, evaluation)
            if outcome.second_look_error is not None:
                logger.warning(
                    "second look failed — keeping the first evaluation",
                    extra=log_extra(
                        job_id=job.id, title=job.title, error=outcome.second_look_error
                    ),
                )
            if len(outcome.evaluations) > 1:
                stats.second_looks += 1
                if outcome.chosen is outcome.evaluations[1]:
                    stats.second_looks_kept += 1
            saved = outcome.chosen
            if saved is None:
                logger.warning(
                    "job evaluation failed",
                    extra=log_extra(job_id=job.id, title=job.title, error=outcome.error),
                )
                db.record_filter_log(
                    FilterLogEntry(job.id, "llm_error", "llm_call_failed", outcome.error, _now())
                )
                stats.unverified += 1
                stats.llm_errors += 1
            else:
                stats.sent_to_llm += 1
        if saved is not None:
            db.save_evaluation(saved)
            stats._bump_new_verdict(saved.verdict.value)

        for follower in followers.pop((job.description_hash, compute_details_hash(job)), []):
            if saved is None:
                stats.unverified += 1
            else:
                stats.cache_hits += 1
                db.save_evaluation(replace(saved, id=None, job_id=follower.id))
                stats._bump_verdict(saved.verdict.value)

    with make_client(settings) as http_client:
        jobs = db.get_active_jobs()
        for job in jobs:
            if (
                limit is not None
                and (stats.sent_to_llm + stats.companies_classified + stats.triaged) >= limit
            ):
                break

            company = db.get_company(job.company_id)
            if company is None or not company.active:
                # A deactivated company's postings keep their history but leave the pool: nothing
                # re-crawls its board to close them, so they'd otherwise be re-checked forever.
                continue
            stats.jobs_considered += 1

            job_overrides = db.get_manual_overrides("job", job.id)
            if "verdict" in job_overrides:
                stats.manual_overrides_applied += 1
                evaluation = _manual_override_evaluation(
                    job, company, Verdict(job_overrides["verdict"])
                )
                current = db.get_evaluation_for_job(job.id)
                # Saved once, not on every run: evaluations keep their history.
                if not (
                    current is not None
                    and current.model_name == "manual_override"
                    and current.verdict == evaluation.verdict
                    and current.description_hash == job.description_hash
                ):
                    db.save_evaluation(evaluation)
                stats._bump_verdict(evaluation.verdict.value)
                continue

            company_overrides = db.get_manual_overrides("company", company.id)
            if "classification" in company_overrides:
                company = replace(
                    company,
                    classification=CompanyClassification(company_overrides["classification"]),
                )

            filter_result = apply_factual_filters(job, company, settings.min_base_salary)
            if not filter_result.passed:
                if not db.has_filter_log(job.id, filter_result.reason):
                    db.record_filter_log(
                        FilterLogEntry(
                            job.id,
                            "factual_filter",
                            filter_result.reason,
                            filter_result.detail,
                            _now(),
                        )
                    )
                    stats.newly_filtered += 1
                stats.factual_rejected += 1
                continue

            if (
                company.classification == CompanyClassification.UNKNOWN
                and "classification" not in company_overrides
                and client is not None
            ):
                homepage_text = fetch_homepage_text(http_client, company.domain)
                try:
                    # Batched, it's a round of its own: no screening has started yet.
                    with batcher.participant() if batcher is not None else nullcontext():
                        result, in_tok, out_tok, cache_write_tok, cache_read_tok = classify_company(
                            client,
                            company.name,
                            company.domain,
                            homepage_text,
                            job.description_text,
                        )
                    stats.input_tokens += in_tok
                    stats.output_tokens += out_tok
                    stats.cache_creation_input_tokens += cache_write_tok
                    stats.cache_read_input_tokens += cache_read_tok
                    stats.companies_classified += 1
                    db.set_company_classification(
                        company.id,
                        CompanyClassification(result.classification),
                        ClassificationSource.LLM,
                        result.confidence,
                        result.evidence,
                    )
                    company = replace(
                        company, classification=CompanyClassification(result.classification)
                    )
                except LlmCallError as exc:
                    logger.warning(
                        "company classification failed",
                        extra=log_extra(company=company.name, error=str(exc)),
                    )

            if company.classification == CompanyClassification.CONSULTING:
                if not db.has_filter_log(job.id, FilterReason.CONSULTING_EMPLOYER):
                    db.record_filter_log(
                        FilterLogEntry(
                            job.id,
                            "factual_filter",
                            FilterReason.CONSULTING_EMPLOYER,
                            f"{company.name} classified as consulting after review",
                            _now(),
                        )
                    )
                    stats.newly_filtered += 1
                stats.factual_rejected += 1
                continue

            key = (job.description_hash, compute_details_hash(job))
            cached = db.get_evaluation_by_hash(
                job.description_hash,
                rubric_versions=(full_rubric, triage_rubric) if refresh_stale else None,
                details_hash=key[1],
            )
            if cached is not None:
                stats.cache_hits += 1
                # A verdict made for another posting with the same text, or an older verdict of this
                # posting whose rubric is current again (a reverted change): copy it forward so it's
                # the posting's newest — what the report reads.
                if not _same_verdict(db.get_evaluation_for_job(job.id), cached):
                    db.save_evaluation(replace(cached, id=None, job_id=job.id))
                stats._bump_verdict(cached.verdict.value)
                continue

            if client is None:
                stats.unverified += 1
                continue

            earlier = db.get_full_evaluation_for_job(job.id)
            if earlier is not None and shortlist_section(earlier) != "rejected_or_unverified":
                triage_exempt.add(key)

            if key in followers:
                followers[key].append(job)
            elif workers == 1 and batcher is None:
                followers[key] = []
                record(screen(job, company))
            else:
                followers[key] = []
                pending.append((job, company))

    _run_calls(pending, screen, record, workers, batcher)

    interests = render_interests(profile)
    if interests:
        _judge_interests(db, settings, interests, client, stats, workers, batcher, limit)

    stats.finished_at = _now()
    if run_id is not None:
        db.finish_evaluation_run(run_id, stats)
    return stats
