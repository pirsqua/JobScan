"""Single structured LLM call: how much would the candidate enjoy the subject of this role?

Made only for roles the evaluation already shortlisted, against the profile's ``work_interests``.
Kept apart from the fit evaluation so that tastes can't hide a role the candidate could get.
Observed: a role ranked near the top of the shortlist on its stack alone, and its subject was one the
candidate would never have wanted to work on."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import ValidationError

from jobscan.llm.client import AnthropicClient, LlmCallError, StructuredResult
from jobscan.llm.prompts import (
    INTEREST_SYSTEM,
    build_interest_user_message,
    build_interests_block,
)
from jobscan.llm.schemas import INTEREST_SCHEMA, InterestResult
from jobscan.models import Company, Interest, InterestJudgment, JobPosting


def judge_interest(
    client: AnthropicClient, interests: str, company: Company, job: JobPosting, input_hash: str
) -> tuple[InterestJudgment, StructuredResult]:
    """The judgment, and the raw result for its token counts. ``input_hash`` is what
    ``interest_input_hash`` gives for this posting. Raises LlmCallError on any failure."""
    assert job.id is not None
    result = client.call_structured(
        system=INTEREST_SYSTEM,
        user_message=build_interest_user_message(company, job),
        schema=INTEREST_SCHEMA,
        cacheable_prefix=build_interests_block(interests),
    )
    try:
        parsed = InterestResult.model_validate(result.data)
    except ValidationError as exc:
        raise LlmCallError(f"interest response failed schema validation: {exc}") from exc
    judgment = InterestJudgment(
        job_id=job.id,
        interest=Interest(parsed.interest),
        subject=parsed.subject,
        reason=parsed.reason,
        model_name=client.model,
        input_hash=input_hash,
        created_at=datetime.now(UTC),
    )
    return judgment, result
