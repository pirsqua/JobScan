"""BambooHR hosted careers page adapter.

The careers page every BambooHR customer gets ({company}.bamboohr.com/careers) reads two public,
unauthenticated JSON endpoints, which this adapter reads too:
``GET https://{company}.bamboohr.com/careers/list`` lists every open posting (title, department,
location; no description), and ``GET .../careers/{id}/detail`` returns one posting's HTML
description and its published pay ("compensation": free text such as "$120,000 - $140,000").
Confirmed live on ScalePad (``scalepad``) on 2026-11-27. ``board_id`` is the subdomain.

As with Workday, the list carries no description, so the job-family title gate runs before the
detail requests: a board's sales and support postings cost nothing.

Where a posting is: ``location`` is the office, when the role has one; remote roles leave it empty
and name the employee's region in ``atsLocation`` instead. ``locationType`` is a code BambooHR
doesn't document. On ScalePad, whose postings all say roles "are structured as remote or hybrid",
"1" marks every posting with only a region and "2" every posting with an office, so "1" is read as
remote. That is an inference from one company, so only "1" is mapped: if it is wrong, a hybrid role
reaches the LLM rather than a remote one being rejected here. "2" and anything else are left to the
location text and the description.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

import httpx
from pydantic import ValidationError

from jobscan.adapters.base import AdapterError, SourceAdapter
from jobscan.adapters.schemas import (
    BambooHRDetailResponse,
    BambooHRJobBrief,
    BambooHRListResponse,
    BambooHRLocation,
)
from jobscan.job_family import is_engineering_title
from jobscan.logging_setup import get_logger, log_extra
from jobscan.models import AtsType, RawPosting, SalarySource, WorkplaceType

LIST_URL = "https://{company}.bamboohr.com/careers/list"
DETAIL_URL = "https://{company}.bamboohr.com/careers/{job_id}/detail"
DETAIL_CONCURRENCY = 4
REMOTE_LOCATION_TYPE = "1"

logger = get_logger("adapters.bamboohr")


class BambooHRAdapter(SourceAdapter):
    ats_type = AtsType.BAMBOOHR

    def fetch_postings(self, board_id: str) -> Iterable[RawPosting]:
        try:
            response = self.client.get(LIST_URL.format(company=board_id))
            response.raise_for_status()
            listing = BambooHRListResponse.model_validate_json(response.content)
        except httpx.HTTPError as exc:
            raise AdapterError(f"bamboohr board '{board_id}': request failed: {exc}") from exc
        except ValidationError as exc:
            raise AdapterError(
                f"bamboohr board '{board_id}': unexpected response shape: {exc}"
            ) from exc

        matched = [brief for brief in listing.result if is_engineering_title(brief.jobOpeningName)]
        with ThreadPoolExecutor(max_workers=DETAIL_CONCURRENCY) as pool:
            results = pool.map(lambda brief: self._fetch_detail(board_id, brief), matched)
            return [posting for posting in results if posting is not None]

    def _fetch_detail(self, board_id: str, brief: BambooHRJobBrief) -> RawPosting | None:
        url = DETAIL_URL.format(company=board_id, job_id=brief.id)
        try:
            response = self.client.get(url)
            response.raise_for_status()
            opening = BambooHRDetailResponse.model_validate_json(response.content).result.jobOpening
        except (httpx.HTTPError, ValidationError) as exc:
            # One posting pulled mid-crawl shouldn't drop the rest of the board; the crawl closes
            # nothing on an incomplete board.
            logger.warning(
                "bamboohr job detail fetch failed",
                extra=log_extra(board_id=board_id, job_id=brief.id, error=str(exc)),
            )
            self.incomplete = True
            return None

        description = opening.description or ""
        if opening.compensation:
            description += f"<p>Compensation: {opening.compensation}</p>"
        share_url = (
            opening.jobOpeningShareUrl or f"https://{board_id}.bamboohr.com/careers/{brief.id}"
        )
        return RawPosting(
            source_job_id=brief.id,
            title=(opening.jobOpeningName or brief.jobOpeningName).strip(),
            location_raw=_place(opening.location) or _place(opening.atsLocation),
            employment_type_raw=opening.employmentStatusLabel,
            description_html=description or None,
            description_text=None,
            posting_url=share_url,
            apply_url=share_url,
            department=opening.departmentLabel,
            published_at=opening.datePosted,
            salary_source=SalarySource.NONE,
            workplace_type=(
                WorkplaceType.REMOTE if opening.locationType == REMOTE_LOCATION_TYPE else None
            ),
        )


def _place(location: BambooHRLocation | None) -> str | None:
    if location is None:
        return None
    parts = (location.city, location.state, location.country or location.addressCountry)
    return ", ".join(part.strip() for part in parts if part and part.strip()) or None
