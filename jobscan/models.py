"""Canonical data models shared across the crawl, filter, evaluate and report stages.

Plain dataclasses are used (not an ORM) so the SQLite layer in ``db.py`` can stay a thin,
explicit mapping instead of hiding schema decisions behind a framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jobscan.config import ModelPricing, Settings


class AtsType(str, Enum):
    """Greenhouse/Ashby/Lever/Workday/Jobvite/SmartRecruiters/Avature/Rippling/JazzHR/iCIMS/
    Workable/Jibe/Oracle/DirectEmployers/Pinpoint/Gem/BambooHR have real adapters (see
    jobscan.adapters.ADAPTERS). The rest are recorded-but-not-yet-crawlable — a
    registry curator can note that a company uses e.g. Taleo without the import failing, and
    jobscan.crawl already skips any company whose ats_type has no entry in ADAPTERS (reported as
    "no adapter registered" rather than attempted). Keep such companies active=false until a real
    adapter exists. Workday's board_id encodes "{tenant}/{cluster}/{site}" (see
    jobscan.adapters.workday) rather than a single token.

    A single company's bespoke careers site is CUSTOM, which has no adapter. If one is ever worth
    crawling it gets a value of its own rather than an adapter on CUSTOM, since ADAPTERS is keyed
    by ats_type and every other custom company would be routed through it.

    AVATURE is a multi-tenant enterprise ATS whose gating is tenant-specific, not platform-wide:
    some companies' boards 403/reCAPTCHA-gate their job search (confirmed live), others serve the
    same pages as plain unauthenticated HTML with no captcha anywhere in the flow.
    jobscan.adapters.avature handles the latter; a gated tenant simply fails that adapter's
    requests and surfaces as a failed board, not a silent bad result.

    RIPPLING is Rippling's built-in ATS/job-board product (ats.rippling.com/{slug}/jobs) — a
    Next.js app whose job list/detail data is fetched from its own `_next/data/{buildId}/...`
    JSON endpoints (see jobscan.adapters.rippling); confirmed live with no bot-gating.

    JAZZHR is JazzHR's white-labeled public job board, hosted at {company}.applytojob.com — a
    plain server-rendered HTML list page plus a schema.org JobPosting JSON-LD block on each
    detail page (the same de facto standard Jobvite's adapter already reads, just from a
    different host); confirmed live with no bot-gating and real structured salary data.

    Recurring enterprise ATS platforms below have no adapter yet and are recorded specifically
    (not folded into CUSTOM) so future adapter work has a real target and a curator's finding
    isn't lost: Eightfold's own search/listing API 403/reCAPTCHA-gates automated access — its
    marketing/landing career pages render fine, the block is on the actual job-search API;
    Taleo/Phenom/SuccessFactors simply haven't been investigated for a crawlable API yet.

    ICIMS is iCIMS's classic server-rendered job portal ({portal}.icims.com) plus a JobPosting
    JSON-LD block per detail page (see jobscan.adapters.icims); confirmed live with no bot-gating
    on some customers' portals. Others list nothing there because their jobs are served through
    iCIMS's newer career-site front end instead, which has no adapter.

    WORKABLE is Workable's hosted job board (apply.workable.com/{account}), read through the JSON
    API that board itself calls (see jobscan.adapters.workable); confirmed live with structured
    salary and no bot-gating.

    JIBE is iCIMS's career-site product (formerly Jibe), the front end serving some
    customers' jobs when their classic iCIMS portals list nothing; ORACLE is Oracle
    Recruiting Cloud (Fusion HCM Candidate Experience); DIRECTEMPLOYERS is DirectEmployers
    Association's member career microsites; PINPOINT is Pinpoint's public postings feed. Each reads
    the JSON the board's own front end reads (see the adapter docstrings); all confirmed live
    without bot-gating on 2026-10-12. Dayforce's own recruiting portal is not among them: its job
    search answers 403 behind Cloudflare bot management (still 403 on 2026-11-27).

    GEM is Gem ATS's documented public Job Board API (jobs.gem.com/{board}); BAMBOOHR is the JSON
    the hosted BambooHR careers page ({company}.bamboohr.com/careers) reads. Both confirmed live
    without bot-gating on 2026-11-27."""

    GREENHOUSE = "greenhouse"
    ASHBY = "ashby"
    LEVER = "lever"
    WORKDAY = "workday"
    JOBVITE = "jobvite"
    SMARTRECRUITERS = "smartrecruiters"
    RIPPLING = "rippling"
    JAZZHR = "jazzhr"
    AVATURE = "avature"
    ICIMS = "icims"
    WORKABLE = "workable"
    JIBE = "jibe"
    ORACLE = "oracle"
    DIRECTEMPLOYERS = "directemployers"
    PINPOINT = "pinpoint"
    GEM = "gem"
    BAMBOOHR = "bamboohr"
    TALEO = "taleo"
    PHENOM = "phenom"
    EIGHTFOLD = "eightfold"
    SUCCESSFACTORS = "successfactors"
    CUSTOM = "custom"


class CompanyClassification(str, Enum):
    PRODUCT = "product"
    CONSULTING = "consulting"
    UNKNOWN = "unknown"


class ClassificationSource(str, Enum):
    SEED = "seed"
    LLM = "llm"
    MANUAL = "manual"


class RemoteScope(str, Enum):
    REMOTE_US = "remote_us"
    REMOTE_US_RESTRICTED = "remote_us_restricted"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNKNOWN = "unknown"


class WorkplaceType(str, Enum):
    """A source ATS's own structured remote/hybrid/onsite field (Ashby/Lever workplaceType,
    SmartRecruiters location.remote/hybrid, Avature "Work mode", ...) — far more reliable than
    inferring from a location string, so it takes precedence when present."""

    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class EmploymentType(str, Enum):
    FULL_TIME = "full_time"
    CONTRACT = "contract"
    PART_TIME = "part_time"
    INTERN = "intern"
    UNKNOWN = "unknown"


class SalarySource(str, Enum):
    STRUCTURED = "structured"
    DESCRIPTION = "description"
    NONE = "none"


class JobStatus(str, Enum):
    ACTIVE = "active"
    CLOSED = "closed"


class Verdict(str, Enum):
    STRONG_MATCH = "strong_match"
    PLAUSIBLE_MATCH = "plausible_match"
    BORDERLINE = "borderline"
    REJECT = "reject"


class ScopeFit(str, Enum):
    """How this posting's scope compares to demonstrated experience — separate from verdict,
    which is about qualification match. A title saying "Senior" doesn't make a role at_level."""

    AT_LEVEL = "at_level"
    ONE_STEP_UP = "one_step_up"
    TWO_PLUS_STEPS_UP = "two_plus_steps_up"
    BELOW_LEVEL = "below_level"
    # Only ever set by code, on a triage screen-out: the cheap screen never assesses scope, and a
    # placeholder like two_plus_steps_up read as a judgment (one was on a role triage had thought
    # was BELOW level). Not offered to the LLM — jobscan.llm.schemas.ScopeFit is the LLM's set.
    NOT_ASSESSED = "not_assessed"


class WorkFit(str, Enum):
    """Whether a role's day-to-day work is in the candidate's lane — judged from what the team does,
    not only from its qualifications list. Caps the report tier: see reports.data._report_section."""

    IN_LANE = "in_lane"
    PARTLY_OUTSIDE = "partly_outside"
    OUTSIDE = "outside"


class Interest(str, Enum):
    """How much the candidate would enjoy a role's subject, by their profile's ``work_interests``.
    Judged apart from whether they could get it, and only for shortlisted roles: it orders the
    report's Apply next list and never moves a role between tiers."""

    LOVE = "love"
    LIKE = "like"
    PASSABLE = "passable"
    DISLIKE = "dislike"
    NEVER = "never"


class FrontendFit(str, Enum):
    """Whether the share of a role's work that is frontend UI work is one the candidate profile
    accepts. A candidate without professional React or Angular experience loses a frontend-heavy
    full-stack role to applicants who have it, however well the backend half fits."""

    COMPATIBLE = "compatible"
    # More frontend than the profile accepts. Takes the role off the shortlist: see
    # reports.data._report_section.
    TOO_HEAVY = "too_heavy"

    @property
    def disqualifies(self) -> bool:
        return self is not FrontendFit.COMPATIBLE


class WorkingHoursFit(str, Enum):
    """Whether the hours a posting states pass the working-hours filter in the candidate
    profile's hard filters."""

    COMPATIBLE = "compatible"
    # The stated hours, overlap or time zone fail that filter — required, or merely preferred when
    # the filter says a preference fails it too. A hard-filter failure: see
    # reports.data._report_section.
    CONFLICTS = "conflicts"

    @property
    def disqualifies(self) -> bool:
        return self is not WorkingHoursFit.COMPATIBLE


class RequirementImportance(str, Enum):
    CENTRAL = "central"
    SECONDARY = "secondary"


class RequirementStrength(str, Enum):
    """How the posting's own wording frames a qualification — recorded before ``importance`` so a
    "helpful"/"ideally"/"a plus" item can't be scored as a central requirement (observed live: one
    posting's "Go or TypeScript ... are helpful" was treated as the role's central requirement)."""

    REQUIRED = "required"
    STRONGLY_IMPLIED = "strongly_implied"
    PREFERRED = "preferred"
    TRAIT_OR_INTEREST = "trait_or_interest"


class EvidenceClassification(str, Enum):
    DIRECTLY_DEMONSTRATED = "directly_demonstrated"
    CREDIBLY_TRANSFERABLE = "credibly_transferable"
    WEAKLY_INFERRED = "weakly_inferred"
    NOT_DEMONSTRATED = "not_demonstrated"


class SpecialistTenureClassification(str, Enum):
    MEETS = "meets"
    ADJACENT = "adjacent"
    INSUFFICIENT = "insufficient"
    NOT_APPLICABLE = "not_applicable"


@dataclass
class RequirementEvidence:
    requirement: str
    importance: RequirementImportance
    evidence_classification: EvidenceClassification
    candidate_evidence: str
    posting_evidence: str
    # None on evaluations cached before this field existed.
    stated_as: RequirementStrength | None = None


@dataclass
class SpecialistTenureAssessment:
    classification: SpecialistTenureClassification
    specialty: str
    explanation: str


@dataclass
class Company:
    """A row in the employer registry."""

    name: str
    domain: str | None
    careers_url: str | None
    ats_type: AtsType
    board_id: str
    id: int | None = None
    classification: CompanyClassification = CompanyClassification.UNKNOWN
    classification_source: ClassificationSource | None = None
    classification_confidence: float | None = None
    classification_evidence: str | None = None
    active: bool = True
    last_crawled_at: datetime | None = None
    discovery_source: str | None = None
    notes: str | None = None
    # True when the candidate has personally applied to this employer, independent of any
    # automated scoring — always keep a company the candidate has applied to, regardless of
    # what the registry's own fit/culture heuristics say about it.
    applied: bool = False
    # The candidate's own researched grade of the employer's culture (0-10), how much evidence is
    # behind it, what that evidence was — or, unscored, why there's no score — and when it was
    # checked. From the registry; shown in the reports. No code filters or ranks on it — JobScan
    # doesn't judge culture itself.
    culture_score: float | None = None
    culture_confidence: str | None = None
    culture_basis: str | None = None
    culture_checked: date | None = None


@dataclass
class RawPosting:
    """What a source adapter hands back, before normalization."""

    source_job_id: str
    title: str
    location_raw: str | None
    employment_type_raw: str | None
    description_html: str | None
    description_text: str | None
    posting_url: str | None
    apply_url: str | None
    department: str | None = None
    published_at: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    salary_source: SalarySource = SalarySource.NONE
    workplace_type: WorkplaceType | None = None


@dataclass
class JobPosting:
    """A normalized, persisted job posting."""

    company_id: int
    source: AtsType
    source_job_id: str
    title: str
    location_raw: str | None
    remote_scope: RemoteScope
    employment_type_raw: str | None
    employment_type: EmploymentType
    description_text: str
    description_html: str | None
    description_hash: str
    posting_url: str | None
    apply_url: str | None
    department: str | None
    published_at: datetime | None
    first_seen_at: datetime
    last_seen_at: datetime
    id: int | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    salary_source: SalarySource = SalarySource.NONE
    closed_at: datetime | None = None
    status: JobStatus = JobStatus.ACTIVE
    # Kept alongside remote_scope so the LLM can see it: "remote" on a posting that lists a city is
    # affirmative remote evidence the location string and the text alone may never state.
    workplace_type: WorkplaceType | None = None


@dataclass
class Evaluation:
    """The LLM's structured verdict on a single job description snapshot.

    ``verdict`` is qualification match; ``scope_fit`` is separately whether the role's actual
    scope (not its title) is at, above, or below demonstrated experience — a "Senior" title with
    matching keywords does not by itself make a role ``at_level``.
    """

    job_id: int
    description_hash: str
    verdict: Verdict
    confidence: float
    scope_fit: ScopeFit
    evidence_coverage_percent: int
    specialist_tenure_assessment: SpecialistTenureAssessment
    requirement_evidence: list[RequirementEvidence]
    growth_dimensions: list[str]
    hidden_staff_signals: list[str]
    compensation_assessment: str
    remote_employment_verification: str
    required_matches: list[str]
    required_gaps: list[str]
    preferred_only_gaps: list[str]
    minor_caveats: list[str]
    evidence: list[str]
    credibility_assessment: str
    why_this_is_or_is_not_gettable: str
    is_product_company: bool
    primary_rejection_reason: str | None
    model_name: str
    created_at: datetime
    id: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Defaults True so evaluations cached before this field existed aren't retroactively treated
    # as "not worth applying" — only newly-evaluated postings get the stricter routing.
    worth_applying: bool = True
    # Separate from input_tokens (non-cached portion only) because prompt caching bills them at
    # different rates — see EvaluateStats.estimated_cost_usd.
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    # Fingerprint of the prompt, tool schema and candidate profile this verdict was made under
    # (jobscan.llm.prompts.evaluation_rubric_version, or triage_rubric_version for a triage
    # screen-out); None on evaluations from before it was recorded. The
    # cache is keyed by the posting's text and details, so without this a rubric fix would never
    # reach a posting already judged — see evaluate_all(refresh_stale=...).
    rubric_version: str | None = None
    # jobscan.normalize.compute_details_hash of the posting this verdict was judged on — its title,
    # location, salary and the rest of what the prompt reads besides the description. The cache
    # reuses a verdict only for a posting whose description and details both match. A copy keeps
    # its original's.
    details_hash: str | None = None
    # The posting's own words on working hours or time zone, and how they fit the profile's
    # working-hours filter. None when not assessed (triage screen-outs, manual overrides,
    # evaluations from before the field).
    working_hours_quote: str = ""
    working_hours_fit: WorkingHoursFit | None = None
    # What the team's engineers do day to day, and how that work sits with the candidate's lane.
    # None when not assessed, as above.
    day_to_day_work: str = ""
    work_fit: WorkFit | None = None
    # Whether that work's frontend share is one the profile accepts. None when not assessed, as above.
    frontend_fit: FrontendFit | None = None


@dataclass
class InterestJudgment:
    """Whether the candidate would want a shortlisted role, by the subject of its work."""

    job_id: int
    interest: Interest
    subject: str  # what the team's software is about, in one sentence
    reason: str
    model_name: str
    # Fingerprint of everything the call sent: the prompt, schema, interests, model settings and
    # the posting. A judgment whose input would differ today is made again.
    input_hash: str
    created_at: datetime


@dataclass
class ManualOverride:
    entity_type: str  # "job" | "company"
    entity_id: int
    field: str
    value: str
    reason: str | None
    created_at: datetime
    id: int | None = None


@dataclass
class FilterLogEntry:
    job_id: int
    stage: str  # "factual_filter" | "llm_error"
    reason: str
    detail: str | None
    created_at: datetime
    id: int | None = None


@dataclass
class CrawlRunStats:
    started_at: datetime
    companies_attempted: int = 0
    companies_succeeded: int = 0
    boards_failed: list[str] = field(default_factory=list)
    postings_fetched: int = 0
    postings_out_of_family: int = 0
    new_postings: int = 0
    changed_postings: int = 0
    closed_postings: int = 0
    finished_at: datetime | None = None
    id: int | None = None


@dataclass
class EvaluateStats:
    # Every run re-checks every active posting, so jobs_considered, factual_rejected, cache_hits,
    # verdict_counts and unverified describe the whole pool at the time of the run, not this run's
    # work. newly_filtered and new_verdict_counts below are this run's own results — reports keep
    # the two apart (observed: "0 new postings" printed beside "1744 factually rejected").
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    jobs_considered: int = 0
    factual_rejected: int = 0
    companies_classified: int = 0
    sent_to_llm: int = 0
    cache_hits: int = 0
    manual_overrides_applied: int = 0
    verdict_counts: dict[str, int] = field(default_factory=dict)
    unverified: int = 0
    # Postings that failed a factual filter for the first time this run (a newly logged reason).
    newly_filtered: int = 0
    # Verdicts made this run — triage screen-outs and full evaluations — not reused from cache.
    new_verdict_counts: dict[str, int] = field(default_factory=dict)
    llm_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Populated once prompt caching is in use (system prompt + tool schema + candidate profile
    # are cached on every job-eval/company-eval call — see AnthropicClient.call_structured). Tracked
    # separately from input_tokens because Anthropic bills them at different rates: a cache write
    # costs more than a normal input token, a cache read costs much less.
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    # Cheap first-pass screen (jobscan.llm.triage) — tracked entirely separately from the fields
    # above because it typically runs a different, cheaper model than the main evaluation, so it
    # needs its own token counts and its own model name to look up its own pricing tier.
    triaged: int = 0
    triage_skipped: int = 0
    # Skips the triage model asked for that its quoted evidence didn't support (see
    # jobscan.llm.triage.skip_is_substantiated) — sent on to the full evaluation instead. Not persisted.
    triage_overruled: int = 0
    # Near-miss full evaluations given a second look, and how many of those the second one won
    # (see jobscan.evaluate._is_near_miss). Not persisted; their tokens are in the counts above.
    second_looks: int = 0
    second_looks_kept: int = 0
    triage_input_tokens: int = 0
    triage_output_tokens: int = 0
    triage_cache_creation_input_tokens: int = 0
    triage_cache_read_input_tokens: int = 0
    triage_model: str | None = None
    # Shortlisted roles whose interest was judged this run (jobscan.llm.interest), and those a run
    # without a client left unjudged. Not persisted; the tokens are in the main counts above.
    interests_judged: int = 0
    interests_unjudged: int = 0
    # Every LLM call of the run went through the Message Batches API (jobscan.llm.batch), which
    # bills half the standard rate for every kind of token.
    batched: bool = False
    finished_at: datetime | None = None
    id: int | None = None

    # The 5-minute cache write's multiplier of the base input price, the same on every model. The
    # cache read's differs by model, so it's configured with the model's price (ModelPricing).
    _CACHE_WRITE_MULTIPLIER = 1.25
    _BATCH_MULTIPLIER = 0.5

    @staticmethod
    def _tier_cost(
        input_tokens: int,
        output_tokens: int,
        cache_creation_input_tokens: int,
        cache_read_input_tokens: int,
        pricing: ModelPricing,
    ) -> float:
        return (
            input_tokens / 1_000_000 * pricing.input_per_million
            + cache_creation_input_tokens
            / 1_000_000
            * pricing.input_per_million
            * EvaluateStats._CACHE_WRITE_MULTIPLIER
            + cache_read_input_tokens
            / 1_000_000
            * pricing.input_per_million
            * pricing.cache_read_multiplier
            + output_tokens / 1_000_000 * pricing.output_per_million
        )

    def estimated_cost_usd(self, settings: Settings) -> float | None:
        pricing = settings.pricing_for(settings.anthropic_model)
        if pricing is None:
            return None
        cost = self._tier_cost(
            self.input_tokens,
            self.output_tokens,
            self.cache_creation_input_tokens,
            self.cache_read_input_tokens,
            pricing,
        )
        if self.triage_model:
            triage_pricing = settings.pricing_for(self.triage_model)
            if triage_pricing is not None:
                cost += self._tier_cost(
                    self.triage_input_tokens,
                    self.triage_output_tokens,
                    self.triage_cache_creation_input_tokens,
                    self.triage_cache_read_input_tokens,
                    triage_pricing,
                )
        return cost * self._BATCH_MULTIPLIER if self.batched else cost

    def _bump_verdict(self, verdict: str) -> None:
        self.verdict_counts[verdict] = self.verdict_counts.get(verdict, 0) + 1

    def _bump_new_verdict(self, verdict: str) -> None:
        self._bump_verdict(verdict)
        self.new_verdict_counts[verdict] = self.new_verdict_counts.get(verdict, 0) + 1
