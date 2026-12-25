"""The candidate profile: reading the file (jobscan.profile) and the text the models get of it."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from jobscan.cli import main
from jobscan.llm.prompts import JOB_EVAL_SYSTEM, TRIAGE_SYSTEM, render_profile_text
from jobscan.profile import CandidateProfile, ProfileError, Skills, WorkInterests, load_profile
from tests.fakes import EXAMPLE_PROFILE, write_profile

FACTS = """
min_base_salary: 150000
candidate_state: OR
candidate_state_name: Oregon
candidate_time_zone: Pacific
"""


def profile_file(tmp_path: Path, extra: str) -> Path:
    path = tmp_path / "candidate_profile.yaml"
    path.write_text(FACTS + extra, encoding="utf-8")
    return path


class TestLoading:
    @pytest.mark.parametrize("section", [CandidateProfile, Skills, WorkInterests])
    def test_the_example_shows_every_key(self, section: type[BaseModel]):
        profile = load_profile(EXAMPLE_PROFILE)
        shown = {
            CandidateProfile: profile,
            Skills: profile.skills,
            WorkInterests: profile.work_interests,
        }[section]
        assert shown.model_fields_set == set(section.model_fields)

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            # Before the check, the section was dropped and nothing said so.
            (
                "acomplishments:\n  - Built it\n",
                r"acomplishments is not a key .*did you mean accompl",
            ),
            ("skills:\n  professionl:\n    - Python\n", r"skills.professionl .*mean professional"),
            ("work_interests:\n  hate:\n    - Ads\n", r"work_interests.hate is not a key"),
            # YAML reads an unquoted "Name: text" item as a mapping.
            ("accomplishments:\n  - Tracking API: 2 s to 200 ms\n", r"accomplishments.0 .*quotes"),
            ("education: [unclosed\n", r"isn't valid YAML"),
        ],
    )
    def test_a_mistake_is_an_error_that_names_it(self, tmp_path: Path, extra: str, message: str):
        with pytest.raises(ProfileError, match=message):
            load_profile(profile_file(tmp_path, extra))

    def test_a_key_with_nothing_under_it_is_the_same_as_none(self, tmp_path: Path):
        profile = load_profile(profile_file(tmp_path, "certifications:\nwork_interests:\n"))
        assert (profile.certifications, profile.work_interests) == ([], None)


class TestRendering:
    def test_empty_sections_are_left_out(self, tmp_path: Path):
        text = render_profile_text(load_profile(profile_file(tmp_path, "")))
        headings = [block.split(":\n")[0].split(" (")[0] for block in text.split("\n\n")]
        assert headings == ["Pay rule", "Hard filters"]

    def test_each_skill_is_listed_under_how_it_was_gained(self):
        text = render_profile_text(load_profile(EXAMPLE_PROFILE))
        assert "Self-study only:\n- Kubernetes, from an online course\n" in text
        assert "Light use (some experience, not depth):\n- Django, Flask\n- Docker\n" in text

    def test_the_rules_the_code_also_checks_come_from_the_same_facts(self, tmp_path: Path):
        """The salary floor was once written out in three sections beside the number the code reads."""
        path = write_profile(
            tmp_path / "profile.yaml",
            min_base_salary=171000,
            candidate_state_name="Oregon",
            candidate_time_zone="Pacific",
            excluded_time_zones=["Eastern", "Central"],
        )
        text = render_profile_text(load_profile(path))
        assert "$171,000" in text and "$160,000" not in text
        assert "available to an employee living in Oregon" in text and "Colorado" not in text
        assert (
            "fit a Pacific Time day. A role that requires or prefers working Eastern or Central"
            in (text)
        )

    def test_without_excluded_zones_the_hours_only_have_to_fit_the_day(self, tmp_path: Path):
        text = render_profile_text(load_profile(profile_file(tmp_path, "")))
        assert "\n- Working hours that fit a Pacific Time day.\n" in text

    def test_the_candidates_own_filters_follow_the_ones_everyone_has(self):
        text = render_profile_text(load_profile(EXAMPLE_PROFILE))
        assert text.rstrip().endswith("- Employer is not a gambling company")

    def test_the_prompts_hold_no_facts_about_one_candidate(self):
        """Observed: the evaluation prompt itself said "~15 years" and "(Azure, SQL Server)", so
        anyone else's profile was judged beside those."""
        for prompt in (JOB_EVAL_SYSTEM, TRIAGE_SYSTEM):
            assert "15 years" not in prompt
            assert "for this candidate" not in prompt


class TestCommand:
    def test_profile_prints_what_each_call_is_sent(self, capsys):
        assert main(["profile"]) == 0
        fit, interests = capsys.readouterr().out.split("# Sent only with the interest check:")
        assert "Professional skills (done at work):" in fit and "Accounting software" not in fit
        assert "Passable:\n- Accounting software" in interests
