"""The candidate profile: the YAML file that says who the candidate is, what they have done and what
they want. ``jobscan.llm.prompts`` turns it into the text the models read; ``jobscan.config`` takes
the few facts the code itself checks.

A key the pipeline doesn't know is an error. Unchecked, a misspelled section was simply never sent:
the model judged every posting without it, and nothing said so."""

from __future__ import annotations

import difflib
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ProfileError(RuntimeError):
    """Raised when the candidate profile can't be read as written."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _empty_keys_count_as_left_out(cls, data: object) -> object:
        """``certifications:`` with nothing under it is None in YAML."""
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value is not None}
        return data


class Skills(_Section):
    """What the candidate can do, grouped by how they came to do it. The group is what a posting's
    requirement is judged by: the evaluation schema gives each one its evidence class
    (``RequirementEvidenceItem.evidence_classification``)."""

    professional: list[str] = []
    light_use: list[str] = []
    personal_projects: list[str] = []
    self_study: list[str] = []
    not_demonstrated: list[str] = []


class WorkInterests(_Section):
    love: list[str] = []
    like: list[str] = []
    passable: list[str] = []
    dislike: list[str] = []
    never: list[str] = []


class CandidateProfile(_Section):
    # Facts the code checks. The remote, working-hours and pay rules the model reads are written
    # from them too, so the two can't disagree.
    min_base_salary: int = Field(gt=0)
    candidate_state: str
    candidate_state_name: str
    candidate_time_zone: str
    # Time zones whose working hours rule a posting out, required or merely preferred.
    excluded_time_zones: tuple[str, ...] = ()

    # Who the candidate is and what they have done.
    headline: str = ""
    location: str = ""
    education: list[str] = []
    certifications: list[str] = []
    work_history: list[str] = []
    skills: Skills = Skills()
    accomplishments: list[str] = []

    # What they want.
    target_roles: list[str] = []
    stretch_roles: list[str] = []
    do_not_target: list[str] = []
    favored_work: list[str] = []
    company_preferences: list[str] = []
    # Beyond the ones every candidate has (jobscan.llm.prompts._hard_filters).
    hard_filters: list[str] = []
    # Exceptions the model should know when reading a posting against this candidate.
    reading_notes: list[str] = []
    # Read only by the interest check, never by the evaluation of fit.
    work_interests: WorkInterests | None = None


def _describe(error: dict, known: dict[str, type[BaseModel]]) -> str:
    where = ".".join(str(part) for part in error["loc"])
    if error["type"] == "missing":
        return f"{where} is missing"
    if error["type"] == "extra_forbidden":
        section = known.get(str(error["loc"][-2]) if len(error["loc"]) > 1 else "")
        names = list((section or CandidateProfile).model_fields)
        close = difflib.get_close_matches(str(error["loc"][-1]), names, n=1)
        return f"{where} is not a key the pipeline reads" + (
            f" (did you mean {close[0]}?)" if close else ""
        )
    if error["type"] == "string_type" and isinstance(error["input"], dict):
        return f'{where} contains a colon followed by a space: put the whole item in "quotes"'
    return f"{where}: {error['msg']}"


def load_profile(path: Path) -> CandidateProfile:
    """Raises ProfileError, listing everything wrong at once."""
    if not path.exists():
        raise ProfileError(f"no candidate profile at {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ProfileError(f"the candidate profile ({path}) isn't valid YAML: {exc}") from exc
    try:
        return CandidateProfile.model_validate(data)
    except ValidationError as exc:
        sections: dict[str, type[BaseModel]] = {"skills": Skills, "work_interests": WorkInterests}
        problems = "; ".join(_describe(dict(error), sections) for error in exc.errors())
        raise ProfileError(f"the candidate profile ({path}) has problems: {problems}") from exc
