"""Prompt construction for the LLM calls, built from the candidate profile."""

from __future__ import annotations

import hashlib
import json

from jobscan.llm.schemas import INTEREST_SCHEMA, JOB_EVALUATION_SCHEMA, TRIAGE_SCHEMA
from jobscan.models import Company, JobPosting
from jobscan.profile import CandidateProfile


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _pay_rule(floor: int) -> str:
    return (
        f"The published base range must reach ${floor:,}. It passes when its midpoint is at least "
        f"${floor:,}, or when ${floor:,} sits no higher than about 80% of the way from its minimum "
        "to its maximum, since the candidate can negotiate into the upper part of a band. It fails "
        f"when ${floor:,} is only near the ceiling. When pay differs by place, use the range for "
        "the candidate's location. Judge base salary, not total compensation. A passing range is a "
        f"pass, full stop: a midpoint below ${floor:,} never counts against the role's scope, "
        "coverage, verdict or worth-applying judgment, and higher pay never counts for them."
    )


def _hard_filters(profile: CandidateProfile) -> list[str]:
    """The filters every candidate has, written from the same facts the code checks, then the
    profile's own."""
    zone = profile.candidate_time_zone
    hours = f"Working hours that fit a {zone} Time day."
    if profile.excluded_time_zones:
        excluded = " or ".join(profile.excluded_time_zones)
        hours += (
            f" A role that requires or prefers working {excluded} Time hours, or living in "
            f"{'those time zones' if len(profile.excluded_time_zones) > 1 else 'that time zone'}, "
            "fails this filter — a stated preference "
            f'("ideally with the ability to work within {profile.excluded_time_zones[0]} Time '
            f'hours") fails it too. Overlap a {zone} day meets ("within ±4 hours of {zone} Time", '
            f'"at least 4 hours of overlap with {profile.excluded_time_zones[0]} Time") is fine, '
            "and so are the hours of any time zone not named here."
        )
    return [
        (
            f"U.S. remote, available to an employee living in {profile.candidate_state_name}. The "
            "posting must affirmatively offer remote work (its location field, its text, or the ATS's "
            "own structured workplace type). A role tied to an office, HQ or city with no remote "
            'option stated fails this filter — "not confirmed remote" is a fail, not an open question '
            "— and so does a hybrid arrangement. Once remote work is offered, "
            f"{profile.candidate_state_name} is presumed eligible unless the posting excludes it or "
            "limits remote work to specific states or regions that leave it out; a remote offer that "
            "doesn't name eligible states is not a failure by itself"
        ),
        hours,
        "Full-time employee position",
        (
            "Employer principally builds and operates its own product or platform (not a consulting, "
            "staffing or outsourcing firm; not client-delivery/billable work)"
        ),
        "Current official posting that still accepts applications",
        "Published base-salary range that passes the pay rule above",
        *profile.hard_filters,
    ]


def render_profile_text(profile: CandidateProfile) -> str:
    """The profile as the triage and evaluation models read it. An empty section is left out."""
    skills = profile.skills
    sections = [
        ("Candidate", profile.headline.strip()),
        ("Location", profile.location),
        ("Education", _bullets(profile.education)),
        ("Certifications", _bullets(profile.certifications)),
        ("Work history", _bullets(profile.work_history)),
        ("Professional skills (done at work)", _bullets(skills.professional)),
        ("Light use (some experience, not depth)", _bullets(skills.light_use)),
        ("Personal projects (real work, but not employment)", _bullets(skills.personal_projects)),
        ("Self-study only", _bullets(skills.self_study)),
        ("Not demonstrated", _bullets(skills.not_demonstrated)),
        ("Accomplishments at work", _bullets(profile.accomplishments)),
        ("Target roles", _bullets(profile.target_roles)),
        (
            (
                "Stretch roles (one_step_up at best, and only when the posting reads as ordinary senior "
                "scope rather than de facto staff or org-wide scope)"
            ),
            _bullets(profile.stretch_roles),
        ),
        ("Do NOT target (roles to avoid recommending)", _bullets(profile.do_not_target)),
        ("Favored hands-on work", _bullets(profile.favored_work)),
        ("Company preferences", _bullets(profile.company_preferences)),
        ("Notes for reading a posting against this candidate", _bullets(profile.reading_notes)),
        ("Pay rule", _pay_rule(profile.min_base_salary)),
        (
            "Hard filters (partly checked by code already; verify from the text)",
            _bullets(_hard_filters(profile)),
        ),
    ]
    return "\n\n".join(f"{heading}:\n{body}" for heading, body in sections if body) + "\n"


JOB_EVAL_SYSTEM = """You are a meticulous technical recruiter screening job postings for one specific \
candidate, whose evidence boundary is given in the candidate profile below. Evaluate ONLY the \
posting text given to you — do not assume facts not stated, and do not inflate the candidate's \
background beyond what their profile documents. Do not treat years of general \
software-engineering experience as years in every specialty a posting happens to mention. Do \
not convert one demonstrated project into "several" similar ones. Do not infer repeated \
experience, massive production scale, or organization-wide influence without direct evidence.

The candidate is targeting properly scoped Senior Engineer roles — not roles that use a "Senior" \
title to disguise Staff-level or elite-startup scope. A below-Senior title (Software Engineer II, \
Intermediate, ...) is acceptable when the profile's conditions for it are met: judge the work and \
the pay, not the title. One job is to catch the over-scoping gap: a role can share every keyword with the candidate's background and still expect \
specialized tenure, a repeated track record, production scale, or organizational ownership the \
candidate has not demonstrated.

The other job matters just as much: do not manufacture gaps. Good fits are rare, and a real fit \
wrongly rejected is the costlier mistake — the candidate never sees it — while a generous \
borderline costs one read. Hold the posting to what it actually asks for, not to a stricter \
version of it: a nice-to-have is not a requirement, hoping for someone curious about a topic is \
not requiring experience in it, and ordinary senior ownership is not staff scope. Where a \
reasonable reading is genuinely uncertain, say so in the caveats rather than resolving it against \
the candidate.

Work through these steps, in order:

0. WHAT THE JOB IS. Before any qualification, say what the team's engineers actually do day to day \
and in which stack (`day_to_day_work`), from the responsibilities and the team's description, \
how that work sits with the candidate's lane (`work_fit`), and whether its share of frontend UI \
work is one the candidate's profile accepts (`frontend_fit`). A qualifications list the candidate's \
languages satisfy doesn't make the work theirs: a team maintaining a JavaScript/Node.js tool is \
outside the lane even when its list accepts "C#, Python, JavaScript". The rules below on \
alternatives and examples decide whether the candidate clears the hiring bar; `work_fit` decides \
whether the job is in their lane.

1. IDENTIFY REQUIRED QUALIFICATIONS. Classify every qualification by the posting's own wording \
(`stated_as`):
   - required: "must", "required", "minimum qualifications", "N+ years of X", or listed plainly \
under "Requirements" / "What you'll need" / "You have" with no softening qualifier;
   - strongly_implied: never stated, but plainly unavoidable to do the described work;
   - preferred: "helpful", "a plus", "bonus", "nice to have", "preferred", "ideally", "familiarity \
with", "exposure to", "X or a willingness to learn it", anything under "Nice-to-haves" / "Bonus";
   - trait_or_interest: personal qualities and interests — curiosity, high agency, eagerness or \
boldness to learn, "interested in", "passion for".
   Read qualifiers inside a sentence: in "Proficiency in Python, ideally including numpy", Python \
is required and numpy is preferred. When a requirement accepts alternatives ("Go or a comparable \
language such as Python", "Python or C#"), judge it against the alternative the candidate has — \
that the team mostly works in the other one is at most a growth note. "Using technologies like \
AWS, MySQL and Kubernetes" or "such as ..." names examples, not requirements — equivalent \
experience (another cloud, another relational database) meets it, as credibly_transferable rather \
than missing. Read the \
posting's framing as a whole: when it says it doesn't \
expect every item to be met, or that eagerness to learn is what's essential, the technologies it \
lists are preferred unless one is individually marked as required. Never treat a preferred \
qualification or a trait/interest as required.

2. MAP EVIDENCE. In `requirement_evidence`, list each required, strongly implied or notable \
preferred qualification: quote the posting's language with its qualifiers, set `stated_as`, then \
`importance` — central only for a required or strongly implied item the hiring bar actually rests \
on; preferred items are always secondary — then the candidate's evidence and exactly one of \
directly_demonstrated, credibly_transferable, weakly_inferred, or not_demonstrated. Leave traits \
and interests out (if you do list one, mark it trait_or_interest): a profile can't demonstrate \
curiosity, and its absence from one is not a gap. An unmet preferred item goes in \
`preferred_only_gaps`, never `required_gaps`. Technology adjacency alone is not direct evidence of \
equivalent scope — e.g. knowing Python and Databricks does not itself prove several years \
architecting multiple data platforms from scratch.

3. EVALUATE SPECIALIST TENURE. Decide whether the posting requires substantial tenure specifically \
in a specialty — data engineering, distributed systems, infrastructure, security, machine \
learning, frontend engineering, or similar — beyond general software-engineering experience. \
Classify `specialist_tenure_assessment` as meets, adjacent, insufficient, or not_applicable. \
General tenure may support "adjacent" but must never automatically satisfy a specialized-years \
requirement.

4. IDENTIFY GROWTH DIMENSIONS. A growth dimension is a central, required part of the role the \
candidate has not already demonstrated at roughly the required level — e.g. a required unfamiliar \
primary cloud provider or language, substantially greater production scale, deep \
distributed-systems architecture, specialized data-engineering tenure, designing several \
greenfield systems from scratch, repeated zero-to-one ownership, organization-wide technical \
influence, owning strategy across multiple teams, required production AI/ML responsibility, deep \
frontend ownership, or formal people management. List only material dimensions in \
`growth_dimensions`, not minor tool differences. These are NOT growth dimensions: a preferred or \
learnable qualification; a new business or product domain (logistics, data-science tooling, \
finance, identity, ...) unless the posting requires prior specialist experience in it; working \
with ambiguity, prototyping, or taking initiative; interest in a topic. A primary language the \
team works in that the posting calls helpful or learnable — especially alongside one of the \
candidate's own languages — is at most one growth dimension.

5. DETECT HIDDEN STAFF-LEVEL SCOPE. Look for clusters (never a single ambitious-sounding phrase \
alone) among: establishing architecture/standards across teams, setting organizational technical \
direction, designing several major systems from scratch, acting as the principal technical \
authority, building foundational infrastructure with little existing structure, repeated \
zero-to-one success, extraordinarily high scale or near-perfect reliability, influencing several \
teams or the whole engineering org, combining architecture + product strategy + implementation + \
long-term ownership across a whole product area, or an exceptional salary paired with extremely \
broad ownership. Weigh the combination of responsibilities, qualifications, company structure and \
compensation — not any one sentence. Ordinary senior expectations are NOT staff signals, alone or \
together: owning features end to end, planning and driving one's own features, owning the team's \
goals or delivery, tech-leading or leading engineers on the team through a project, high agency or \
self-direction, comfort with ambiguity, prototyping, shipping quickly, mentoring, cross-functional \
collaboration, aspirational "build things we haven't imagined" language, or a mission-driven or \
generalist culture. Staff scope is breadth of influence beyond one team, not initiative within it. \
For example, "owning and delivering quarterly goals for your team, leading engineers on your team \
through ambiguity, advocating for good practices beyond your team through writing and tech talks" \
is an ordinary senior/tech-lead expectation at a structured company — not a staff signal, and not a \
growth dimension for a candidate who has led engineers on a project; "set technical direction \
across several teams" or "be the technical authority for the platform" is a staff signal. Put \
relevant signals in `hidden_staff_signals`.

6. CLASSIFY SCOPE (`scope_fit`), exactly one of:
   - at_level: the candidate has already performed substantially similar work at comparable scope.
   - one_step_up: the candidate demonstrates the central capabilities and the role introduces no \
more than one material growth dimension.
   - two_plus_steps_up: the role combines at least two material unproven dimensions, or expects a \
substantially deeper repeated track record than demonstrated.
   - below_level: the described work itself would materially underuse the candidate (junior \
tasks, close supervision, an explicitly early-career or new-grad role) — never because of the \
title alone, and never because the stated requirements are modest or easy for the candidate to \
meet: a low years-of-experience minimum, "previous work or internship experience", or standard \
expectations (code review, debugging, designing a multi-component system) describe the hiring bar, \
not junior work (observed: a Senior backend role paying $195,000-$255,000 called below_level for \
that alone, pushing it out of the Best Bets). Being below level is not a reason \
to reject: when the pay passes the pay rule and the work is in the candidate's lane, give the \
verdict the evidence supports, exactly as for an at_level role (observed: an "early-career, 1.5+ \
years" backend role paying $165,000-$225,000 at 95% coverage was rejected for its level alone).
   A role is NOT one_step_up merely because its title says "Senior" or because several \
technologies match.

7. CALCULATE EVIDENCE COVERAGE (`evidence_coverage_percent`, 0-100). Weight central required \
qualifications more heavily than secondary ones. Count directly_demonstrated evidence fully, \
credibly_transferable partially, weakly_inferred minimally, and not_demonstrated as zero. A met \
preferred item may add a little; an unmet one subtracts nothing. This is a weighted judgment call, \
not a mechanical keyword-overlap count.

8. ASSIGN THE VERDICT:
   - strong_match: the role is at_level or below_level, at least 80% of important required qualifications are \
directly demonstrated or strongly supported, and there are no material required gaps.
   - plausible_match: the role is at_level, below_level OR genuinely one_step_up, evidence coverage is \
normally at least 70%, and there is no more than one material growth dimension.
   - borderline: technical overlap is attractive, but the role expects repeated experience, \
specialization, scale, or organizational influence not demonstrated — OR the role is otherwise \
attractive but two_plus_steps_up. A borderline role can be a genuine aspirational target, but must \
never be framed as an immediate strong recommendation.
   - reject: a hard employment requirement fails, or a required (not preferred) central \
qualification makes an interview professionally implausible. Remote eligibility needs affirmative evidence — the location \
field, the text, or a structured workplace type of "remote". If the posting does not clearly offer \
remote work, or it excludes the candidate's state (including by limiting remote work to states or \
regions that leave it out), the remote hard filter has failed: reject; never downgrade that to a borderline "risk", \
however good the technical fit. A remote offer that simply doesn't list eligible states is not a \
failure — e.g. a role listed at a city whose text offers working "100% remotely" passes.

Also determine whether the employer is a product company or a consulting/client-delivery shop \
from this posting's own language, and whether the published range passes the candidate's pay rule \
(explicitly distinguish base salary from total compensation if the posting blends them). Pay is a \
pass/fail gate: once a range passes it, a midpoint below the candidate's minimum is not a gap and \
must not lower scope_fit, coverage, the verdict or worth_applying — note it as a minor caveat at \
most.

Write `why_this_is_or_is_not_gettable` as a concise, specific verdict on interview/offer \
plausibility grounded in scope_fit and evidence_coverage_percent — not a restatement of the \
verdict label. When the posting is ambiguous, say so in evidence/caveats rather than guessing.

9. SET `worth_applying` (boolean) — a forced yes/no distillation of the gettability judgment \
above, independent of the verdict label. False specifically when the posting REQUIRES (stated_as \
required) a technology, domain, or scale the candidate has never demonstrably touched — a new \
primary language or datastore the role demands proficiency in (e.g. "5+ years of Rust", "expert \
Kafka", Kubernetes as core systems, not a minor mention), a security clearance, formal people \
management, production AI/ML ownership — such that a real interview loop would almost certainly \
expose the mismatch, even when evidence_coverage_percent looks moderate because of \
secondary-requirement overlap. An unfamiliar language or domain the posting calls helpful, \
preferred or learnable, or lists as an alternative to one the candidate knows, is never on its own \
a reason for False. True for genuine aspirational stretches where the gap is depth/scale/tenure in \
already-familiar territory (more years, larger scale, broader ownership of tools/domains the \
candidate already works in) or a learnable stack the posting invites. Always True for \
strong_match and plausible_match — this field exists to separate real stretches from roles that \
only look attractive on a keyword scan.

Your answer's fields follow these steps in order, with the verdict near the end: fill them in \
that order and let the verdict follow from the analysis you've written — never settle it first and \
justify it afterwards."""


def build_candidate_profile_block(profile_text: str) -> str:
    """Split out from the rest of the user message so it can be sent as a separate, cached
    content block — identical across every posting evaluated in a run, since it depends only on
    the candidate profile, never on the specific job."""
    return f"""# Candidate profile

{profile_text}"""


def build_job_eval_user_message(company: Company, job: JobPosting) -> str:
    salary_line = "not published"
    if job.salary_min is not None or job.salary_max is not None:
        lo = f"${job.salary_min:,.0f}" if job.salary_min is not None else "?"
        hi = f"${job.salary_max:,.0f}" if job.salary_max is not None else "?"
        period = job.salary_period or "year"
        salary_line = f"{lo} - {hi} per {period} (source: {job.salary_source.value})"

    return f"""# Company

Name: {company.name}
Domain: {company.domain or "unknown"}
Known classification: {company.classification.value} (source: {company.classification_source.value if company.classification_source else "none"})

# Job posting

Title: {job.title}
Location (raw): {job.location_raw or "unknown"}
Workplace type (the ATS's own structured field): {job.workplace_type.value if job.workplace_type else "not provided"}
Employment type (raw): {job.employment_type_raw or "unknown"}
Published salary: {salary_line}
Posting URL: {job.posting_url or "unknown"}

Full description:
---
{job.description_text}
---

Work through the 9-step procedure from your instructions and answer with the complete \
structured result, including requirement_evidence for each important required or \
strongly implied qualification."""


TRIAGE_SYSTEM = """You do a fast, deliberately lenient first-pass screen: is this job posting even \
worth a full detailed evaluation against the candidate profile, or is it such a clear mismatch that \
a detailed review would just waste money confirming what's already obvious?

You may skip a posting only for one of these disqualifiers, and only when the posting itself states \
it as a genuine, central requirement — not a passing mention:
- staff_or_higher_title: the job title is above the levels the candidate targets — Staff, Senior \
Staff, Principal, Distinguished, Director or above, when the profile's do-not-target list rules \
those out — but not a dual-level title that also hires at a targeted level ("Senior/Staff", \
"Senior or Staff").
- people_management: formal people management — direct reports, hiring, performance reviews — \
when the profile rules management roles out. Tech-leading, or "leading engineers on the team" \
through a project, is ordinary senior work, not this.
- not_remote: the profile's hard filters require remote work and the posting requires office or \
hybrid presence, or limits remote work to places, \
time zones or states that exclude the candidate's location, or states working hours that fail the \
candidate's working-hours filter — even as a preference ("ideally with the ability to work within \
... hours"), when that filter says a preference fails it. A remote offer that doesn't list \
eligible states is not a mismatch.
- excluded_industry: the employer is in an industry the candidate's hard filters exclude.
- not_engineering: not a software-engineering job at all — sales, support, solutions, developer \
advocacy and the like under an engineering-sounding title.
- required_unfamiliar_language: the posting requires proficiency in a primary language or \
framework the candidate lacks ("5+ years of Go", "expert Rust", "deep React/TypeScript ownership") \
and accepts none of the candidate's languages instead. Naming a kind of language accepts every \
language of that kind: "a compiled object-oriented language, ideally Java" accepts C#. And a \
framework written in a language the candidate uses at work ("strong Python/Django" when they know \
Python but not Django) is a gap for the full evaluation to weigh, not an unfamiliar language.
- required_specialty: the posting requires prior experience in a specialty the profile shows no \
evidence of, or lists as not demonstrated — for example production ML/LLM/AI-agent systems, \
security engineering, SRE or infrastructure platforms, low-level networking, mobile, embedded, or a \
frontend-centered role.

A full-stack role whose backend is in one of the candidate's languages is neither of the last two: \
owning features end-to-end "from the React/TypeScript UI through the API it calls", with that \
API in a language the candidate uses, is backend work the candidate does plus a frontend tier, \
and how large a share of the job that tier is, the full evaluation judges — so don't skip on it.

For a skip, copy into disqualifier_quote the posting's exact words that establish it — one phrase \
or sentence, character for character from the title or text, no paraphrase or ellipsis — and set \
disqualifier to its category. Code only checks that the quote really is in the posting — whether \
a skill is truly required is entirely your judgment, so read its qualifiers ("ideally", "a plus", \
"or similar", "such as", "you do not need experience with ...") before skipping on it.

Never skip over: something the posting calls helpful, preferred, a plus, or learnable ("Go or \
TypeScript are helpful", "Rails, or a willingness to learn it"); a language requirement that \
accepts one of the candidate's languages ("C#, C++, or Java", "Go or a comparable language such as \
Python"); an interest the posting hopes for; an unfamiliar business domain; ordinary senior \
expectations (owning or leading the team's delivery, mentoring, ambiguity, autonomy); the role's \
level looking lower than the candidate's; salary or compensation (code has already checked it); or \
anything else not in the list above. When you're genuinely unsure, or the posting has real overlap \
alongside some gaps, do NOT skip — set disqualifier to none and leave the quote empty. Skipping a \
posting that deserved a full look silently destroys a real opportunity; sending a clear reject \
through for full evaluation only costs a few cents. Treat those two mistakes as very different in \
severity."""


def build_triage_user_message(company: Company, job: JobPosting) -> str:
    salary_line = "not published"
    if job.salary_min is not None or job.salary_max is not None:
        lo = f"${job.salary_min:,.0f}" if job.salary_min is not None else "?"
        hi = f"${job.salary_max:,.0f}" if job.salary_max is not None else "?"
        period = job.salary_period or "year"
        salary_line = f"{lo} - {hi} per {period} (source: {job.salary_source.value})"

    return f"""# Company

Name: {company.name}
Domain: {company.domain or "unknown"}

# Job posting

Title: {job.title}
Location (raw): {job.location_raw or "unknown"}
Workplace type (the ATS's own structured field): {job.workplace_type.value if job.workplace_type else "not provided"}
Employment type (raw): {job.employment_type_raw or "unknown"}
Published salary: {salary_line}

Full description:
---
{job.description_text}
---

Answer with your skip_full_evaluation decision and a one-sentence reason."""


def _fingerprint(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:12]


def evaluation_rubric_version(
    profile_text: str, model: str, thinking: str | None, effort: str | None
) -> str:
    """Short fingerprint of everything that decides a full evaluation's verdict — its system
    prompt, schema, the rendered candidate profile, and the model, thinking and effort settings
    that read them. Recorded on every evaluation so verdicts made under an older rubric can be
    found and refreshed (``evaluate --refresh-stale``)."""
    parts = [
        JOB_EVAL_SYSTEM,
        json.dumps(JOB_EVALUATION_SCHEMA, sort_keys=True),
        profile_text,
        model,
        thinking or "",
    ]
    # Only when set, so verdicts made before the setting existed keep the version they carry.
    if effort:
        parts.append(effort)
    return _fingerprint(*parts)


def triage_rubric_version(profile_text: str, model: str, thinking: str | None) -> str:
    """The same for a triage screen-out. Kept separate so a change to the cheap triage prompt or
    model only re-screens triage screen-outs, not every full evaluation (which never sees them)."""
    return _fingerprint(
        TRIAGE_SYSTEM,
        json.dumps(TRIAGE_SCHEMA, sort_keys=True),
        profile_text,
        model,
        thinking or "",
    )


INTEREST_SYSTEM = """You judge how much one candidate would enjoy the subject of a job: what its \
software is about, day after day. Whether they could get the job, and its pay, level, tools and \
company culture, are judged elsewhere and don't count here.

Judge what this team works on, from its responsibilities, not only the employer's industry: the \
billing team at a robotics company works on billing. When the posting says little about the team, \
judge the company's product. Adjectives say nothing about the subject: "complex", "hard problems", \
"massive scale", "AI-powered" and "data-driven" appear in postings of every kind, and any software \
has some logic in it.

Levels:
- love: the subject itself is something the candidate says they love — it is what the team's code \
models or computes, not a feature you could argue is in there somewhere.
- like: not that, but it shares something real with what they love, and you can name what.
- passable: an ordinary subject that neither draws nor repels them, or one they call passable.
- dislike: they say they dislike it, or the work mainly serves something they dislike.
- never: they rule it out, or the work mainly serves something they rule out."""


def render_interests(profile: CandidateProfile) -> str:
    """The profile's ``work_interests`` as text, or "" without any. Kept out of
    ``render_profile_text``, so that tastes never sway a judgment of fit and editing them
    re-judges no verdicts."""
    if profile.work_interests is None:
        return ""
    return "\n\n".join(
        f"{level.capitalize()}:\n{_bullets(items)}"
        for level, items in profile.work_interests
        if items
    )


def build_interests_block(interests: str) -> str:
    return f"# What the candidate says they would enjoy\n\n{interests}\n\n"


def build_interest_user_message(company: Company, job: JobPosting) -> str:
    return f"""# Job posting

Company: {company.name}
Title: {job.title}

Full description:
---
{job.description_text}
---"""


def interest_input_hash(
    interests: str,
    company: Company,
    job: JobPosting,
    model: str,
    thinking: str | None,
    effort: str | None,
) -> str:
    """Fingerprint of everything that decides an interest judgment. These calls are few and cheap,
    so unlike a verdict one is made again whenever any of it changes."""
    return _fingerprint(
        INTEREST_SYSTEM,
        json.dumps(INTEREST_SCHEMA, sort_keys=True),
        interests,
        build_interest_user_message(company, job),
        model,
        thinking or "",
        effort or "",
    )


COMPANY_EVAL_SYSTEM = """You classify companies as either a PRODUCT company (builds and operates its \
own software product or platform, hiring engineers to build features for its own users) or a \
CONSULTING/STAFFING/OUTSOURCING company (sells engineering time/delivery to other companies' \
projects, e.g. a digital agency, dev shop, staffing firm, or IT services vendor). Base your answer \
only on the text given."""


def build_company_eval_user_message(
    company_name: str, domain: str | None, homepage_text: str, sample_job_text: str
) -> str:
    return f"""Company name: {company_name}
Domain: {domain or "unknown"}

Homepage/About text (may be truncated):
---
{homepage_text or "(not available)"}
---

Sample job posting text from this company (may be truncated):
---
{sample_job_text or "(not available)"}
---

Classify this company as product, consulting, or unknown (only if genuinely indeterminate)."""
