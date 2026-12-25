"""Markdown report: the few roles to apply to next, run statistics, the candidate's applications
and where each stands, Best Bets, Growth Bets, Attractive Stretches, each shortlisted employer's
culture grade and what it rests on, and a summary of what was rejected or left unverified.
Roles already applied to are listed under Applications, not in the shortlist, and starred (★)
wherever else they appear."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

from jobscan.applications import STATUSES, Application
from jobscan.models import Company, Evaluation, JobPosting, ScopeFit, Verdict, WorkFit
from jobscan.reports.data import (
    ApplicationRow,
    JobReportRow,
    ReportData,
    declined_reason,
    evidence_counts,
    is_declined,
)
from jobscan.timeutil import SEATTLE_TZ


def _days(count: int) -> str:
    return f"{count} day{'' if count == 1 else 's'}"


def _freshness(row: JobReportRow) -> str:
    job, age = row.job, f"{_days(row.age_days)} ago"
    seen = f"first seen {job.first_seen_at.date().isoformat()}"
    if job.published_at:
        line = f"published {job.published_at.date().isoformat()} ({age}); {seen}"
    else:
        line = f"{seen} ({age})"
    return line + _unconfirmed(row)


def _unconfirmed(row: JobReportRow) -> str:
    if row.unconfirmed_since is None:
        return ""
    return f"; board unreachable, last seen {row.unconfirmed_since.isoformat()}"


def _applied_here(row: JobReportRow) -> str:
    """'3 before: 2 awaiting a reply, 1 rejected; last 2026-12-11', or "" for a first application."""
    applications = row.company_applications
    if not applications:
        return ""
    last = max(a.applied_on for a in applications)
    return f"{len(applications)} before: {_status_counts(applications)}; last {last.isoformat()}"


def _applied_here_line(row: JobReportRow) -> list[str]:
    applied_here = _applied_here(row)
    return [f"- Your applications here: {applied_here}"] if applied_here else []


def _render_apply_next(data: ReportData) -> list[str]:
    lines = ["## Apply next", ""]
    if not data.apply_next:
        lines += [
            ("_No Best Bets you'd want at a company you haven't applied to in the last month._"),
            "",
        ]
        return lines
    lines += [
        (
            f"_{len(data.apply_next)} of the {len(data.best_bets)} Best Bets, the ones you'd most "
            "want to work on first: one per company, none at a company you applied to in the last "
            "month, none about something you dislike. Apply, or pass with a reason (`passed` in "
            "your applications file)._"
        ),
        "",
        "| Role | Interest | Salary | Posted | Culture | Your applications here |",
        "|---|---|---|---|---|---|",
    ]
    for row in data.apply_next:
        job = row.job
        role = f"{row.company.name} — {job.title}".replace("|", "\\|")
        lines.append(
            f"| [{role}]({job.apply_url or job.posting_url}) | "
            f"{row.interest.interest.value if row.interest else 'not judged'} | "
            f"{_salary_range(job)} | "
            f"{_days(row.age_days)} ago{_unconfirmed(row)} | "
            f"{_culture_grade(row.company)} | "
            f"{_applied_here(row) or 'none'} |"
        )
    lines.append("")
    return lines


def _interest_line(row: JobReportRow) -> list[str]:
    """What the role's software is about and how much the candidate would enjoy it, once judged."""
    if row.interest is None:
        return []
    judged = row.interest
    return [f"- Interest: **{judged.interest.value}** — {judged.subject} {judged.reason}"]


def _salary_range(job: JobPosting) -> str:
    if job.salary_min is None and job.salary_max is None:
        return "not published"
    lo = f"${job.salary_min:,.0f}" if job.salary_min is not None else "?"
    hi = f"${job.salary_max:,.0f}" if job.salary_max is not None else "?"
    return f"{lo} - {hi} / {job.salary_period or 'year'}"


def _salary_line(job: JobPosting) -> str:
    salary = _salary_range(job)
    return salary if salary == "not published" else f"{salary} (source: {job.salary_source.value})"


def _culture_anchor(company: Company) -> str:
    return f"culture-{company.id}"


def _culture_grade(company: Company) -> str:
    """'7.5/10 (medium confidence)', or "unscored"."""
    if company.culture_score is None:
        return "unscored"
    confidence = f" ({company.culture_confidence} confidence)" if company.culture_confidence else ""
    return f"{company.culture_score:g}/10{confidence}"


def _culture_line(company: Company) -> str:
    """The employer's grade, linked to its entry in the Culture section, which says what it rests
    on or why there is none."""
    return f"- Culture: {_culture_grade(company)} — [why](#{_culture_anchor(company)})"


def _render_culture(data: ReportData) -> list[str]:
    """One entry per employer with a shortlisted role, A to Z: its grade and the evidence behind
    it, written once however many of its roles are listed (one employer once had 12)."""
    lines = [
        "",
        "## Culture",
        "",
        (
            "_Your registry's culture grade for each employer above, when it was checked, and what "
            "it rests on — or why there's no score._"
        ),
        "",
    ]
    companies = {
        row.company.id: row.company
        for row in data.best_bets + data.growth_bets + data.attractive_stretches
    }
    if not companies:
        lines.append("_None._")
        return lines
    for company in sorted(companies.values(), key=lambda c: c.name.casefold()):
        facts = []
        if company.culture_score is not None:
            confidence = (
                f", {company.culture_confidence} confidence" if company.culture_confidence else ""
            )
            facts.append(f"{company.culture_score:g}/10{confidence}")
        if company.culture_checked:
            facts.append(f"checked {company.culture_checked.isoformat()}")
        head = f"**{company.name}**" + (f" ({'; '.join(facts)})" if facts else "")
        basis = company.culture_basis or (
            "no basis recorded" if company.culture_score is not None else "not checked yet"
        )
        lines.append(f'- <a id="{_culture_anchor(company)}"></a>{head}: {basis}')
    return lines


def _evidence_line(ev: Evaluation) -> str:
    """What a shortlist row ranks on within its section, in the order it ranks on them."""
    counts = evidence_counts(ev)
    missing = (
        f"{counts.required_missing} required qualification"
        f"{'s' if counts.required_missing != 1 else ''} missing"
        if counts.required_missing
        else "nothing required missing"
    )
    if counts.central:
        plural = "s" if counts.central != 1 else ""
        central = (
            f"{counts.central_transferable} of {counts.central} central requirement{plural} met "
            f"by transfer, {counts.central_direct} shown directly"
        )
    else:
        central = "no central requirements listed"
    return f"- Evidence: {missing}; {central}; {ev.evidence_coverage_percent}% coverage"


_VERDICT_ORDER = ("strong_match", "plausible_match", "borderline", "reject")


def _verdicts(counts: dict[str, int]) -> str:
    parts = [f"{counts[v]} {v.replace('_', ' ')}" for v in _VERDICT_ORDER if counts.get(v)]
    return ", ".join(parts) or "none"


def _seattle_time(when: datetime | None) -> str:
    return when.astimezone(SEATTLE_TZ).strftime("%Y-%m-%d %H:%M PT") if when else "unknown time"


def _render_stats(data: ReportData) -> list[str]:
    """Two blocks that must not be mixed: what the latest run did, and the state of the whole pool.
    Evaluation re-checks every active posting each run, so its pool-wide counts (all factual
    rejections, every cached verdict) once sat beside "0 new postings" as if they were the run's."""
    cs, es = data.crawl_stats, data.evaluate_stats
    lines = ["## Run statistics", "", "### Latest run", ""]
    if cs:
        failed = f"; {len(cs.boards_failed)} failed:" if cs.boards_failed else ""
        lines.append(
            f"- Crawl ({_seattle_time(cs.started_at)}): **{cs.companies_succeeded}** of "
            f"{cs.companies_attempted} companies crawled{failed}"
        )
        lines += [f"  - {failure}" for failure in cs.boards_failed]
        lines += [
            (
                f"- Postings fetched: {cs.postings_fetched} across all departments, "
                f"{cs.postings_out_of_family} of them outside software engineering (never stored)"
            ),
            f"- **{cs.new_postings}** new, **{cs.changed_postings}** changed, **{cs.closed_postings}** closed",
        ]
    else:
        lines.append("- No crawl on record.")
    if es:
        lines.append(
            f"- Evaluation ({_seattle_time(es.started_at)}): **{es.newly_filtered}** newly rejected by factual filters"
        )
        if es.triage_model:
            lines.append(
                f"- Triage: **{es.triaged}** screened, {es.triage_skipped} skipped before a full evaluation"
            )
        lines.append(f"- Full evaluations: **{es.sent_to_llm}**")
        if es.second_looks:
            lines.append(
                f"- Second looks at near-misses: {es.second_looks} ({es.second_looks_kept} came out better)"
            )
        if es.companies_classified:
            lines.append(f"- Companies newly classified: {es.companies_classified}")
        if es.llm_errors:
            lines.append(f"- LLM errors (left awaiting evaluation): {es.llm_errors}")
        lines.append(f"- New verdicts: {_verdicts(es.new_verdict_counts)}")
        if data.estimated_cost_usd is not None:
            lines.append(f"- Cost: **${data.estimated_cost_usd:,.2f}**")
    else:
        lines.append("- No evaluation on record.")

    pool = data.pool
    lines += [
        "",
        "### Current pool",
        "",
        "_Every active posting at an active company, as of this report._",
        "",
        f"- Active postings: **{pool.active_postings}**",
        f"- Rejected by factual filters (salary, remote, employment type, consulting): **{pool.factually_rejected}**",
        f"- Evaluated: **{pool.evaluated}** — {_verdicts(pool.verdict_counts)}",
        f"- Awaiting evaluation: **{pool.awaiting_evaluation}**",
        (
            f"- Shortlist (not yet applied to): **{len(data.best_bets)}** Best Bets, "
            f"**{len(data.growth_bets)}** Growth Bets, "
            f"**{len(data.attractive_stretches)}** Attractive Stretches"
        ),
    ]
    return lines


def _role(row: JobReportRow) -> str:
    """'Company — Title', starred with the date when the candidate has already applied."""
    name = f"{row.company.name} — {row.job.title}"
    return f"★ {name} (applied {row.applied_on.isoformat()})" if row.applied_on else name


_WORK_FIT_NOTES = {
    WorkFit.PARTLY_OUTSIDE: " — partly outside your lane",
    WorkFit.OUTSIDE: " — outside your lane",
}


def _work_line(ev: Evaluation) -> list[str]:
    """What the team's engineers do day to day, whenever the evaluation says."""
    if not ev.day_to_day_work:
        return []
    return [
        f"- Day to day: {ev.day_to_day_work}{_WORK_FIT_NOTES.get(ev.work_fit, '') if ev.work_fit else ''}"
    ]


def _hours_line(ev: Evaluation) -> list[str]:
    """The posting's own words on working hours, whenever it states any."""
    if not ev.working_hours_quote:
        return []
    note = (
        " — fails the working-hours filter"
        if ev.working_hours_fit and ev.working_hours_fit.disqualifies
        else ""
    )
    return [f'- Working hours: "{ev.working_hours_quote}"{note}']


def _render_applications(data: ReportData) -> list[str]:
    lines = ["", "## Applications", ""]
    if not data.applications:
        lines.append(
            "_None recorded — add them to the applications file in your data folder (`JOBSCAN_DATA_DIR`)._"
        )
        return lines
    lines += [
        _application_summary(data),
        "",
        "| Applied | Role | Posting's age then | Status | Where it stands |",
        "|---|---|---|---|---|",
    ]
    for row in data.applications:
        app = row.application
        standing = row.standing.replace("|", "\\|")
        age = _days(row.posting_age_days) if row.posting_age_days is not None else "unknown"
        lines.append(
            f"| {app.applied_on.isoformat()} | [{app.company} — {app.title}]({app.url}) | "
            f"{age} | {_application_status(row)} | {standing} |"
        )
    return lines


_STATUS_PHRASES = {
    "applied": "awaiting a reply",
    "screening": "screening",
    "interviewing": "interviewing",
    "offer": "offer",
    "rejected": "rejected",
    "withdrawn": "withdrawn",
}


def _application_summary(data: ReportData) -> str:
    """ "**20** applications — 18 awaiting a reply, 1 interviewing, 1 rejected", in STATUSES order."""
    total = len(data.applications)
    counts = _status_counts([row.application for row in data.applications])
    return f"**{total}** application{'' if total == 1 else 's'} — {counts}"


def _status_counts(applications: list[Application]) -> str:
    counts = Counter(application.status for application in applications)
    return ", ".join(
        f"{counts[status]} {_STATUS_PHRASES[status]}" for status in STATUSES if status in counts
    )


def _application_status(row: ApplicationRow) -> str:
    app = row.application
    if row.days_waiting is not None:
        return f"No reply yet ({row.days_waiting} day{'' if row.days_waiting == 1 else 's'})"
    label = app.status.capitalize()
    return f"{label} {app.status_on.isoformat()}" if app.status_on else label


def _render_paused(data: ReportData) -> list[str]:
    """Companies held out of the shortlist until a date, so their roles don't silently vanish."""
    if not data.paused:
        return []
    lines = ["", "## Paused", ""]
    for row in data.paused:
        reason = f" — {row.pause.reason}" if row.pause.reason else ""
        held = f"{row.held_back} shortlisted role{'' if row.held_back == 1 else 's'} held back"
        lines.append(
            f"- **{row.pause.company}** until {row.pause.until.isoformat()}{reason} ({held})"
        )
    return lines


def _render_passed(data: ReportData) -> list[str]:
    """Roles the candidate passed on that would still be shortlisted, with the reason given."""
    if not data.passed:
        return []
    lines = ["", "## Passed on", ""]
    for row in data.passed:
        lines.append(
            f"- {row.company.name} — {row.job.title} ({row.passed.passed_on.isoformat()}): "
            f"{row.passed.reason}"
        )
    return lines


def _render_shortlist(
    title: str, intro: str, rows: list[JobReportRow], empty_note: str
) -> list[str]:
    lines = ["", f"## {title}", "", f"_{intro}_", ""]
    if not rows:
        lines.append(f"_{empty_note}_")
        return lines

    for row in rows:
        job, company, ev = row.job, row.company, row.evaluation
        assert ev is not None
        lines += [
            (
                f"### {_role(row)} ({ev.verdict.value}, {ev.scope_fit.value}, "
                f"confidence {ev.confidence:.2f})"
            ),
            "",
            *_interest_line(row),
            _evidence_line(ev),
            f"- Salary: {_salary_line(job)}",
            _culture_line(company),
            f"- Apply: {job.apply_url or job.posting_url or 'n/a'}",
            f"- Freshness: {_freshness(row)}",
            *_applied_here_line(row),
        ]
        if ev.scope_fit == ScopeFit.BELOW_LEVEL:
            lines.append(
                "- Level: below yours — ask the recruiter whether they'd level you at Senior"
            )
        lines += _work_line(ev)
        lines += _hours_line(ev)
        if ev.required_matches:
            lines.append(f"- Exact matches: {'; '.join(ev.required_matches)}")
        if ev.growth_dimensions:
            lines.append(f"- Growth dimension to note: {'; '.join(ev.growth_dimensions)}")
        if ev.minor_caveats:
            lines.append(f"- Minor caveats: {'; '.join(ev.minor_caveats)}")
        lines.append(f"- Compensation assessment: {ev.compensation_assessment}")
        lines.append(f"- Why this is gettable: {ev.why_this_is_or_is_not_gettable}")
        lines.append(f"- Credibility: {ev.credibility_assessment}")
        lines.append("")

    return lines


def _render_attractive_stretches(rows: list[JobReportRow]) -> list[str]:
    lines = [
        "",
        "## Attractive Stretches",
        "",
        (
            "_Strong technical overlap, but two or more required qualifications you don't have or "
            "meet only by transfer, two or more unproven scope dimensions, or a hidden staff-level "
            "expectation behind an ordinary-looking Senior title. Worth a look, not a first pick._"
        ),
        "",
    ]
    if not rows:
        lines.append("_None._")
        return lines

    for row in rows:
        job, company, ev = row.job, row.company, row.evaluation
        assert ev is not None
        stretch = ev.growth_dimensions or [ev.primary_rejection_reason or ""]
        # A match that would otherwise be a Best or Growth Bet lands here for its level or its work.
        if ev.scope_fit == ScopeFit.BELOW_LEVEL:
            stretch = ["below the candidate's level"] + stretch
        if ev.work_fit == WorkFit.OUTSIDE:
            stretch = ["the day-to-day work is outside your lane"] + stretch
        stretch_text = "; ".join(item for item in stretch if item) or "(not specified)"
        lines += [
            f"### {_role(row)} ({ev.verdict.value}, {ev.scope_fit.value})",
            "",
            *_interest_line(row),
            _evidence_line(ev),
            f"- Salary: {_salary_line(job)}",
            _culture_line(company),
            f"- Apply: {job.apply_url or job.posting_url or 'n/a'}",
            f"- Freshness: {_freshness(row)}",
            *_applied_here_line(row),
            f"- Strong matching areas: {'; '.join(ev.required_matches) if ev.required_matches else '(none noted)'}",
            f"- What makes this a stretch: {stretch_text}",
        ]
        lines += _work_line(ev)
        lines += _hours_line(ev)
        if ev.hidden_staff_signals:
            lines.append(f"- Hidden staff-level signals: {'; '.join(ev.hidden_staff_signals)}")
        lines.append(f"- What would make this credible: {ev.why_this_is_or_is_not_gettable}")
        lines.append(f"- Evidence: {'; '.join(ev.evidence) if ev.evidence else '(none captured)'}")
        lines.append("")
    return lines


def _render_rejected_or_unverified(data: ReportData) -> list[str]:
    lines = ["", "## Rejected or Unverified", ""]
    # Every evaluated posting in no shortlist section: verdict=reject outright, but also e.g. a
    # borderline judged not worth applying, or hours that fail the hours filter — so nothing is
    # silently dropped from every section (see reports.data._report_section).
    llm_declined = [r for r in data.all_evaluated if r.evaluation and is_declined(r.evaluation)]

    lines += [
        f"- Rejected by factual filters: **{data.pool.factually_rejected}**",
        f"- Awaiting evaluation: **{data.pool.awaiting_evaluation}**",
    ]
    lines.append(
        f"- Rejected or not realistically worth applying per the LLM: **{len(llm_declined)}** "
        "(listed below; run `python -m jobscan audit` for the complete factual-filter and "
        "unverified listing with reasons)"
    )
    lines.append("")

    if not llm_declined:
        lines.append("_No LLM rejections to list._")
        return lines

    lines.append("| Company | Title | Verdict | Primary rejection reason |")
    lines.append("|---|---|---|---|")
    for row in llm_declined:
        ev: Evaluation = row.evaluation  # type: ignore[assignment]
        reason = declined_reason(ev).replace("|", "\\|")
        if ev.verdict == Verdict.REJECT:
            verdict_label = "reject"
        elif ev.working_hours_fit and ev.working_hours_fit.disqualifies:
            verdict_label = f"{ev.verdict.value}, but hours fail"
        elif ev.frontend_fit and ev.frontend_fit.disqualifies:
            verdict_label = f"{ev.verdict.value}, but frontend-heavy"
        elif not ev.worth_applying:
            verdict_label = f"{ev.verdict.value}, not worth applying"
        else:
            verdict_label = f"{ev.verdict.value}, {ev.scope_fit.value}"
        title = f"★ {row.job.title}" if row.applied_on else row.job.title
        lines.append(f"| {row.company.name} | {title} | {verdict_label} | {reason} |")
    return lines


def render_markdown(data: ReportData) -> str:
    lines = [f"# JobScan report — {data.generated_at}", ""]
    lines += _render_apply_next(data)
    lines += _render_stats(data)
    lines += _render_applications(data)
    lines += _render_paused(data)
    lines += _render_passed(data)
    lines += _render_shortlist(
        "Best Bets",
        "Matches at or below your level, with nothing required missing and every central "
        "requirement shown directly, not by transfer. In order of age (up to two weeks, up to two "
        "months, older), then coverage.",
        data.best_bets,
        "None right now.",
    )
    lines += _render_shortlist(
        "Growth Bets",
        "One step up with no more than one material growth dimension, or at your level with one "
        "gap: a required qualification missing, or a central one met only by transfer.",
        data.growth_bets,
        "None right now.",
    )
    lines += _render_attractive_stretches(data.attractive_stretches)
    lines += _render_culture(data)
    lines += _render_rejected_or_unverified(data)
    return "\n".join(lines) + "\n"


def write_markdown_report(data: ReportData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(data), encoding="utf-8")
