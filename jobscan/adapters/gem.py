"""Gem ATS job board adapter.

Gem documents a public, unauthenticated Job Board API for companies building their own careers
page: ``GET https://api.gem.com/job_board/v0/{board}/job_posts/`` returns every open post in one
response, a top-level JSON array, with the full HTML description. Paging parameters change nothing
(checked live on 2026-11-27). ``board`` is the path of the company's hosted board,
jobs.gem.com/{board}.

Pay, when published, is only in the description, where the text salary parser finds it.

Where a post is: ``location`` names it, but it is empty on some posts (one board's office roles),
whose ``offices`` carry it instead, so those are joined in that case. ``location_type`` is Gem's
own "remote"/"hybrid"/"in_office".
"""

from __future__ import annotations

from collections.abc import Iterable

import httpx
from pydantic import ValidationError

from jobscan.adapters.base import AdapterError, SourceAdapter
from jobscan.adapters.schemas import GemJobPost, GemJobPostsAdapter
from jobscan.models import AtsType, RawPosting, SalarySource
from jobscan.parsing import parse_workplace_type

BASE_URL = "https://api.gem.com/job_board/v0/{board}/job_posts/"


class GemAdapter(SourceAdapter):
    ats_type = AtsType.GEM

    def fetch_postings(self, board_id: str) -> Iterable[RawPosting]:
        try:
            response = self.client.get(BASE_URL.format(board=board_id))
            response.raise_for_status()
            posts = GemJobPostsAdapter.validate_json(response.content)
        except httpx.HTTPError as exc:
            raise AdapterError(f"gem board '{board_id}': request failed: {exc}") from exc
        except ValidationError as exc:
            raise AdapterError(f"gem board '{board_id}': unexpected response shape: {exc}") from exc
        return [_parse_post(post) for post in posts]


def _parse_post(post: GemJobPost) -> RawPosting:
    return RawPosting(
        source_job_id=post.id,
        # Gem titles carry stray spaces (" Senior Backend Engineer — AI Agents Platform ").
        title=post.title.strip(),
        location_raw=_location(post),
        # "full_time": the employment-type parser reads "full time", not "full_time".
        employment_type_raw=post.employment_type.replace("_", " ")
        if post.employment_type
        else None,
        description_html=post.content,
        description_text=None,
        posting_url=post.absolute_url,
        apply_url=post.absolute_url,
        department=post.departments[0].name if post.departments else None,
        published_at=post.first_published_at or post.updated_at,
        salary_source=SalarySource.NONE,
        workplace_type=parse_workplace_type(post.location_type),
    )


def _location(post: GemJobPost) -> str | None:
    named = (post.location.name or "").strip() if post.location else ""
    if named:
        return named
    places = [
        ((office.location.name if office.location else None) or office.name or "").strip()
        for office in post.offices
    ]
    return "; ".join(dict.fromkeys(place for place in places if place)) or None
