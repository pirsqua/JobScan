from __future__ import annotations

import html
import json

import httpx
import pytest
import respx

from jobscan.adapters.ashby import AshbyAdapter
from jobscan.adapters.avature import AvatureAdapter
from jobscan.adapters.bamboohr import BambooHRAdapter
from jobscan.adapters.base import AdapterError
from jobscan.adapters.directemployers import DirectEmployersAdapter
from jobscan.adapters.esri import EsriAdapter
from jobscan.adapters.gem import GemAdapter
from jobscan.adapters.greenhouse import GreenhouseAdapter
from jobscan.adapters.icims import ICIMSAdapter
from jobscan.adapters.jazzhr import JazzHRAdapter
from jobscan.adapters.jibe import JibeAdapter
from jobscan.adapters.jobvite import JobviteAdapter
from jobscan.adapters.lever import LeverAdapter
from jobscan.adapters.oracle import OracleAdapter
from jobscan.adapters.pinpoint import PinpointAdapter
from jobscan.adapters.rippling import RipplingAdapter
from jobscan.adapters.smartrecruiters import SmartRecruitersAdapter
from jobscan.adapters.workable import WorkableAdapter
from jobscan.adapters.workday import WorkdayAdapter
from jobscan.http_client import RetryTransport
from jobscan.models import (
    AtsType,
    Company,
    EmploymentType,
    RemoteScope,
    SalarySource,
    WorkplaceType,
)
from jobscan.normalize import normalize_posting
from jobscan.parsing import normalize_employment_type


@pytest.fixture()
def http_client():
    # The retry layer production clients carry (jobscan.http_client.make_client).
    with httpx.Client(transport=RetryTransport()) as client:
        yield client


class TestGreenhouseAdapter:
    @respx.mock
    def test_parses_jobs_and_salary_metadata_hint(self, http_client):
        respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 1001,
                            "title": "Senior Backend Engineer",
                            "location": {"name": "Remote - US"},
                            "absolute_url": "https://acme.example.com/jobs/1001",
                            "content": "<p>Join our backend team.</p>",
                            "metadata": [{"name": "Salary Range", "value": "$170,000 - $210,000"}],
                            "departments": [{"name": "Engineering"}],
                            "updated_at": "2026-08-01T00:00:00Z",
                        }
                    ],
                    "meta": {"total": 1},
                },
            )
        )
        adapter = GreenhouseAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "1001"
        assert posting.title == "Senior Backend Engineer"
        assert "170,000" in posting.description_html

    @respx.mock
    def test_entity_escaped_content_is_unescaped_so_the_pay_range_parses(
        self, http_client, settings, sample_company
    ):
        # Observed live (Posit, and ~460 other open Greenhouse postings): content arrives
        # entity-escaped, and left that way the tags survived HTML-to-text as literal text,
        # splitting the standard pay-range block so only the minimum was read — a $141.8K-$187.1K
        # band became a flat $141.8K and failed the salary floor.
        escaped = html.escape(
            '<div class="content-pay-transparency"><div class="pay-range">'
            '<span>$141,800</span><span class="divider">&mdash;</span><span>$187,110 USD</span>'
            "</div></div>"
        )
        respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 7,
                            "title": "Senior Software Engineer",
                            "location": {"name": "USA - Remote"},
                            "absolute_url": "https://acme.example.com/jobs/7",
                            "content": escaped,
                        }
                    ]
                },
            )
        )
        sample_company.id = 1
        posting = next(iter(GreenhouseAdapter(http_client).fetch_postings("acme")))
        job = normalize_posting(posting, sample_company, settings)
        assert "<span" not in job.description_text
        assert (job.salary_min, job.salary_max) == (141800, 187110)

    @respx.mock
    def test_missing_jobs_key_raises_adapter_error(self, http_client):
        respx.get("https://boards-api.greenhouse.io/v1/boards/broken/jobs").mock(
            return_value=httpx.Response(200, json={"unexpected": "shape"})
        )
        adapter = GreenhouseAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("broken"))

    @respx.mock
    def test_http_error_raises_adapter_error(self, http_client):
        respx.get("https://boards-api.greenhouse.io/v1/boards/gone/jobs").mock(
            return_value=httpx.Response(404)
        )
        adapter = GreenhouseAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("gone"))

    @respx.mock
    def test_null_metadata_and_departments_do_not_fail_validation(self, http_client):
        # Observed live: some real Greenhouse boards send an explicit JSON null (not an omitted
        # key) for these fields when there's nothing to report, rather than an empty list.
        respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 42,
                            "title": "Senior Backend Engineer",
                            "location": {"name": "Remote - US"},
                            "absolute_url": "https://acme.example.com/jobs/42",
                            "content": "<p>Join us.</p>",
                            "metadata": None,
                            "departments": None,
                        }
                    ]
                },
            )
        )
        adapter = GreenhouseAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1
        assert postings[0].source_job_id == "42"

    @respx.mock
    def test_list_valued_metadata_value_does_not_fail_validation(self, http_client):
        # Observed live: Greenhouse custom fields (e.g. a multi-select "Office Locations" field)
        # can have a list value, not just a scalar string/number.
        respx.get("https://boards-api.greenhouse.io/v1/boards/acme/jobs").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 43,
                            "title": "Senior Backend Engineer",
                            "location": {"name": "Remote - US"},
                            "absolute_url": "https://acme.example.com/jobs/43",
                            "content": "<p>Join us.</p>",
                            "metadata": [
                                {"name": "Office Locations", "value": ["Seattle", "Remote"]}
                            ],
                            "departments": [],
                        }
                    ]
                },
            )
        )
        adapter = GreenhouseAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1


class TestAshbyAdapter:
    @respx.mock
    def test_parses_jobs_with_compensation(self, http_client):
        respx.get("https://api.ashbyhq.com/posting-api/job-board/acme").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": "abc-123",
                            "title": "Staff Software Engineer",
                            "location": "Remote - US",
                            "isRemote": True,
                            "workplaceType": "Remote",
                            "employmentType": "FullTime",
                            "descriptionPlain": "Build our platform.",
                            "jobUrl": "https://jobs.ashbyhq.com/acme/abc-123",
                            "applyUrl": "https://jobs.ashbyhq.com/acme/abc-123/apply",
                            "department": "Engineering",
                            "publishedAt": "2026-08-01T00:00:00Z",
                            "compensation": {"compensationTierSummary": "$180K – $230K"},
                        }
                    ]
                },
            )
        )
        adapter = AshbyAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1
        posting = postings[0]
        assert posting.workplace_type == WorkplaceType.REMOTE
        assert "180K" in posting.description_text

    @respx.mock
    def test_the_pay_summary_reaches_the_text_from_either_field_and_either_description(
        self, http_client
    ):
        # The salary filter reads pay from the text, so a summary dropped here reads as "no salary".
        def job(job_id, **fields):
            return {
                "id": job_id,
                "title": "Senior Software Engineer",
                "location": "Remote - US",
                **fields,
            }

        respx.get("https://api.ashbyhq.com/posting-api/job-board/acme").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        job(
                            "plain",
                            descriptionPlain="Build it.",
                            compensation={"scrapeableCompensationSalarySummary": "$180K - $230K"},
                        ),
                        job(
                            "html",
                            descriptionHtml="<p>Build it.</p>",
                            compensation={"compensationTierSummary": "$185K - $235K"},
                        ),
                    ]
                },
            )
        )
        postings = {p.source_job_id: p for p in AshbyAdapter(http_client).fetch_postings("acme")}
        assert postings["plain"].description_text.endswith("Compensation: $180K - $230K")
        assert postings["html"].description_html.endswith("<p>Compensation: $185K - $235K</p>")

    @respx.mock
    def test_missing_jobs_key_raises(self, http_client):
        respx.get("https://api.ashbyhq.com/posting-api/job-board/broken").mock(
            return_value=httpx.Response(200, json={})
        )
        adapter = AshbyAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("broken"))

    @respx.mock
    def test_workplace_type_wins_over_misleading_is_remote(self, http_client):
        # Observed live (Plaid): isRemote=True on Hybrid postings located at "San Francisco HQ".
        # Trusting isRemote let them through as ambiguous-remote; workplaceType says Hybrid.
        def job(job_id, **fields):
            return {
                "id": job_id,
                "title": "Senior Software Engineer",
                "location": "San Francisco HQ",
                **fields,
            }

        respx.get("https://api.ashbyhq.com/posting-api/job-board/acme").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        job("hybrid", isRemote=True, workplaceType="Hybrid"),
                        job("no-type-remote", isRemote=True),
                        job("no-type-onsite", isRemote=False),
                    ]
                },
            )
        )
        postings = {p.source_job_id: p for p in AshbyAdapter(http_client).fetch_postings("acme")}
        assert postings["hybrid"].workplace_type == WorkplaceType.HYBRID
        assert (
            postings["no-type-remote"].workplace_type is None
        )  # isRemote=True alone proves nothing
        assert postings["no-type-onsite"].workplace_type == WorkplaceType.ONSITE


class TestLeverAdapter:
    @respx.mock
    def test_parses_jobs_with_structured_salary(self, http_client):
        respx.get("https://api.lever.co/v0/postings/acme").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "id": "lev-1",
                        "text": "Backend Engineer",
                        "categories": {
                            "location": "Remote - US",
                            "commitment": "Full-time",
                            "team": "Platform",
                        },
                        "workplaceType": "remote",
                        "description": "<p>About the role</p>",
                        "lists": [{"text": "Requirements", "content": "<ul><li>SQL</li></ul>"}],
                        "hostedUrl": "https://jobs.lever.co/acme/lev-1",
                        "salaryRange": {
                            "min": 160000,
                            "max": 200000,
                            "currency": "USD",
                            "interval": "per-year-salary",
                        },
                        "createdAt": 1750000000000,
                    }
                ],
            )
        )
        adapter = LeverAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1
        posting = postings[0]
        assert posting.salary_min == 160000
        assert posting.salary_max == 200000
        assert posting.salary_source == SalarySource.STRUCTURED
        assert posting.workplace_type == WorkplaceType.REMOTE
        assert posting.published_at is not None

    @respx.mock
    def test_text_covers_the_lists_and_additional_sections(self, http_client, settings):
        # descriptionPlain covers only the description — observed live: pay written in a
        # "Compensation & Benefits" list section read as "no salary published", and the
        # requirements lists never reached the evaluation.
        respx.get("https://api.lever.co/v0/postings/acme").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "id": "lev-3",
                        "text": "Senior Backend Engineer",
                        "categories": {"location": "Remote - US", "commitment": "Full-time"},
                        "description": "<p>We build grant software.</p>",
                        "descriptionPlain": "We build grant software.",
                        "lists": [
                            {
                                "text": "What we're looking for",
                                "content": "<li>7+ years of Python</li>",
                            },
                            {
                                "text": "Compensation & Benefits",
                                "content": "<li>The target salary range for this role is <strong>175,000 - $220,000</strong> USD</li>",
                            },
                        ],
                        "additional": "<p>We are an equal opportunity employer.</p>",
                        "hostedUrl": "https://jobs.lever.co/acme/lev-3",
                    }
                ],
            )
        )
        posting = next(iter(LeverAdapter(http_client).fetch_postings("acme")))
        company = Company(
            name="Acme",
            domain=None,
            careers_url=None,
            ats_type=AtsType.LEVER,
            board_id="acme",
            id=1,
        )
        job = normalize_posting(posting, company, settings)
        assert "7+ years of Python" in job.description_text
        assert "equal opportunity employer" in job.description_text
        assert (job.salary_min, job.salary_max, job.salary_source) == (
            175000,
            220000,
            SalarySource.DESCRIPTION,
        )

    @respx.mock
    def test_pagination_follows_skip_until_short_page(self, http_client, monkeypatch):
        import jobscan.adapters.lever as lever_module

        monkeypatch.setattr(lever_module, "PAGE_SIZE", 2)

        def make_job(job_id: str) -> dict:
            return {
                "id": job_id,
                "text": f"Engineer {job_id}",
                "categories": {"location": "Remote - US"},
                "hostedUrl": f"https://jobs.lever.co/acme/{job_id}",
            }

        route = respx.get("https://api.lever.co/v0/postings/acme")
        route.side_effect = [
            httpx.Response(200, json=[make_job("1"), make_job("2")]),
            httpx.Response(200, json=[make_job("3")]),
        ]

        adapter = LeverAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert [p.source_job_id for p in postings] == ["1", "2", "3"]
        assert route.call_count == 2

    @respx.mock
    def test_non_list_response_raises_adapter_error(self, http_client):
        respx.get("https://api.lever.co/v0/postings/broken").mock(
            return_value=httpx.Response(200, json={"error": "not found"})
        )
        adapter = LeverAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("broken"))

    @respx.mock
    def test_network_error_raises_adapter_error(self, http_client):
        respx.get("https://api.lever.co/v0/postings/timeout").mock(
            side_effect=httpx.ConnectTimeout("timed out")
        )
        adapter = LeverAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("timeout"))

    @respx.mock
    def test_null_categories_and_lists_do_not_fail_validation(self, http_client):
        # categories/lists are typed Optional defensively, matching the same "APIs send explicit
        # null instead of omitting the key" pattern found live on Greenhouse boards.
        respx.get("https://api.lever.co/v0/postings/acme").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "id": "lev-2",
                        "text": "Backend Engineer",
                        "categories": None,
                        "lists": None,
                        "hostedUrl": "https://jobs.lever.co/acme/lev-2",
                    }
                ],
            )
        )
        adapter = LeverAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1
        assert postings[0].source_job_id == "lev-2"
        assert postings[0].location_raw is None
        assert postings[0].employment_type_raw is None


class TestWorkdayAdapter:
    LIST_URL = "https://acme.wd1.myworkdayjobs.com/wday/cxs/acme/Acme/jobs"
    DETAIL_URL = "https://acme.wd1.myworkdayjobs.com/wday/cxs/acme/Acme/job/US-Remote/Senior-Backend-Engineer_JR1"

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        # The board lists both an engineering and a non-engineering role; only the engineering
        # one's title should trigger a (relatively expensive) per-posting detail request.
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostings": [
                        {
                            "title": "Senior Backend Engineer",
                            "externalPath": "/job/US-Remote/Senior-Backend-Engineer_JR1",
                            "locationsText": "US Remote",
                        },
                        {
                            "title": "Account Executive",
                            "externalPath": "/job/US-Remote/Account-Executive_JR2",
                            "locationsText": "US Remote",
                        },
                    ]
                },
            )
        )
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostingInfo": {
                        "title": "Senior Backend Engineer",
                        "jobDescription": "<p>Build our platform.</p>",
                        "location": "US Remote",
                        "timeType": "Full time",
                        "jobReqId": "JR1",
                        "externalUrl": "https://acme.wd1.myworkdayjobs.com/Acme/job/1",
                    }
                },
            )
        )

        adapter = WorkdayAdapter(http_client)
        postings = list(adapter.fetch_postings("acme/wd1/Acme"))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "JR1"
        assert posting.title == "Senior Backend Engineer"
        assert posting.employment_type_raw == "Full time"
        assert "Build our platform" in posting.description_html

    @respx.mock
    def test_pagination_follows_offset_until_short_page(self, http_client, monkeypatch):
        import jobscan.adapters.workday as workday_module

        monkeypatch.setattr(workday_module, "PAGE_SIZE", 2)

        def make_brief(n: int) -> dict:
            return {
                "title": f"Software Engineer {n}",
                "externalPath": f"/job/US-Remote/Software-Engineer-{n}_JR{n}",
                "locationsText": "US Remote",
            }

        list_route = respx.post(self.LIST_URL)
        list_route.side_effect = [
            httpx.Response(200, json={"jobPostings": [make_brief(1), make_brief(2)]}),
            httpx.Response(200, json={"jobPostings": [make_brief(3)]}),
        ]
        respx.get(url__regex=r".*/job/US-Remote/Software-Engineer-\d_JR\d").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostingInfo": {
                        "title": "Software Engineer",
                        "jobDescription": "<p>Role.</p>",
                        "timeType": "Full time",
                        "jobReqId": "JRX",
                    }
                },
            )
        )

        adapter = WorkdayAdapter(http_client)
        postings = list(adapter.fetch_postings("acme/wd1/Acme"))

        assert list_route.call_count == 2
        assert len(postings) == 3

    @respx.mock
    def test_pagination_stops_at_reported_total_even_if_pages_never_go_short(
        self, http_client, monkeypatch
    ):
        # Observed live (Motorola Solutions): past the real end of results, this API doesn't
        # return a short/empty page to signal "done" — it wraps around and re-serves page 1
        # forever, with `total` still reported normally. Without using `total` to stop, this
        # loops until MAX_PAGES (or forever, before that backstop existed).
        import jobscan.adapters.workday as workday_module

        monkeypatch.setattr(workday_module, "PAGE_SIZE", 2)

        def make_brief(n: int) -> dict:
            return {
                "title": f"Software Engineer {n}",
                "externalPath": f"/job/US-Remote/Software-Engineer-{n}_JR{n}",
            }

        # total=4 real postings, but every page — including ones past the real end — comes back
        # full length (2), simulating the wrap-around.
        list_route = respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"total": 4, "jobPostings": [make_brief(1), make_brief(2)]}
            )
        )
        respx.get(url__regex=r".*/job/US-Remote/Software-Engineer-\d_JR\d").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostingInfo": {
                        "title": "Software Engineer",
                        "jobDescription": "<p>Role.</p>",
                        "jobReqId": "JRX",
                    }
                },
            )
        )

        adapter = WorkdayAdapter(http_client)
        list(adapter.fetch_postings("acme/wd1/Acme"))

        # Stops after offset reaches total=4 (2 pages of 2), not MAX_PAGES.
        assert list_route.call_count == 2

    @respx.mock
    def test_pagination_ignores_a_flaky_zero_total_on_an_otherwise_normal_page(
        self, http_client, monkeypatch
    ):
        import jobscan.adapters.workday as workday_module

        monkeypatch.setattr(workday_module, "PAGE_SIZE", 2)

        def make_brief(n: int) -> dict:
            return {
                "title": f"Software Engineer {n}",
                "externalPath": f"/job/US-Remote/Software-Engineer-{n}_JR{n}",
            }

        list_route = respx.post(self.LIST_URL)
        list_route.side_effect = [
            # First page inconsistently reports total=0 despite having real postings.
            httpx.Response(200, json={"total": 0, "jobPostings": [make_brief(1), make_brief(2)]}),
            httpx.Response(200, json={"total": 3, "jobPostings": [make_brief(3)]}),
        ]
        respx.get(url__regex=r".*/job/US-Remote/Software-Engineer-\d_JR\d").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostingInfo": {
                        "title": "Software Engineer",
                        "jobDescription": "<p>Role.</p>",
                        "jobReqId": "JRX",
                    }
                },
            )
        )

        adapter = WorkdayAdapter(http_client)
        postings = list(adapter.fetch_postings("acme/wd1/Acme"))

        assert list_route.call_count == 2
        assert len(postings) == 3

    @respx.mock
    def test_pagination_stops_at_max_pages_if_total_is_never_reached(
        self, http_client, monkeypatch
    ):
        # Backstop for the case where `total` is missing/wrong for every page — must not hang.
        import jobscan.adapters.workday as workday_module

        monkeypatch.setattr(workday_module, "PAGE_SIZE", 2)
        monkeypatch.setattr(workday_module, "MAX_PAGES", 3)

        def make_brief(n: int) -> dict:
            return {
                "title": f"Software Engineer {n}",
                "externalPath": f"/job/US-Remote/Software-Engineer-{n}_JR{n}",
            }

        list_route = respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(200, json={"jobPostings": [make_brief(1), make_brief(2)]})
        )
        respx.get(url__regex=r".*/job/US-Remote/Software-Engineer-\d_JR\d").mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostingInfo": {
                        "title": "Software Engineer",
                        "jobDescription": "<p>Role.</p>",
                        "jobReqId": "JRX",
                    }
                },
            )
        )

        adapter = WorkdayAdapter(http_client)
        list(adapter.fetch_postings("acme/wd1/Acme"))

        assert list_route.call_count == 3

    @respx.mock
    def test_detail_fetch_failure_is_skipped_not_fatal(self, http_client):
        # A single bad requisition (removed mid-crawl, malformed detail page, ...) shouldn't drop
        # the rest of an otherwise-healthy board.
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobPostings": [
                        {
                            "title": "Senior Backend Engineer",
                            "externalPath": "/job/US-Remote/Senior-Backend-Engineer_JR1",
                        }
                    ]
                },
            )
        )
        respx.get(self.DETAIL_URL).mock(return_value=httpx.Response(404))

        adapter = WorkdayAdapter(http_client)
        postings = list(adapter.fetch_postings("acme/wd1/Acme"))
        assert postings == []

    @respx.mock
    def test_list_http_error_raises_adapter_error(self, http_client):
        respx.post(self.LIST_URL).mock(return_value=httpx.Response(500))
        adapter = WorkdayAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme/wd1/Acme"))

    def test_malformed_board_id_raises_adapter_error(self, http_client):
        with pytest.raises(AdapterError):
            list(WorkdayAdapter(http_client).fetch_postings("acme"))

    def test_board_id_with_blank_segment_raises_adapter_error(self, http_client):
        with pytest.raises(AdapterError):
            list(WorkdayAdapter(http_client).fetch_postings("acme//Acme"))

    @respx.mock
    def test_board_id_query_string_becomes_applied_facets(self, http_client):
        # A tenant's own search facets ride along in board_id and must reach the server as the
        # list request's appliedFacets (repeated names collected into one list), while the
        # list/detail URLs are built from only the tenant/cluster/site part.
        bodies = []

        def list_handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "total": 1,
                    "jobPostings": [
                        {
                            "title": "Senior Backend Engineer",
                            "externalPath": "/job/US-Remote/Senior-Backend-Engineer_JR1",
                        }
                    ],
                },
            )

        respx.post(self.LIST_URL).mock(side_effect=list_handler)
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                json={"jobPostingInfo": {"title": "Senior Backend Engineer", "jobReqId": "JR1"}},
            )
        )

        adapter = WorkdayAdapter(http_client)
        postings = list(
            adapter.fetch_postings(
                "acme/wd1/Acme?locationCountry=US1&locationCountry=CA2&jobFamilyGroup=ENG"
            )
        )

        assert bodies[0]["appliedFacets"] == {
            "locationCountry": ["US1", "CA2"],
            "jobFamilyGroup": ["ENG"],
        }
        assert detail_route.call_count == 1
        assert postings[0].source_job_id == "JR1"


class TestJobviteAdapter:
    LIST_URL = "https://jobs.jobvite.com/acme"
    DETAIL_URL = "https://jobs.jobvite.com/acme/job/abc123"

    LIST_HTML = """
    <html><body>
        <h3 class="h2">Engineering</h3>
        <table class="jv-job-list">
            <tbody>
                <tr>
                    <td class="jv-job-list-name"><a href="/acme/job/abc123">Senior Backend Engineer</a></td>
                    <td class="jv-job-list-location">United States</td>
                </tr>
            </tbody>
        </table>
        <h3 class="h2">Sales</h3>
        <table class="jv-job-list">
            <tbody>
                <tr>
                    <td class="jv-job-list-name"><a href="/acme/job/xyz789">Account Executive</a></td>
                    <td class="jv-job-list-location">Remote</td>
                </tr>
            </tbody>
        </table>
    </body></html>
    """

    @staticmethod
    def detail_html(json_ld: str, extra_blocks: str = "") -> str:
        return f"""
        <html><head>
        {extra_blocks}
        <script type="application/ld+json">{json_ld}</script>
        </head><body>Detail page</body></html>
        """

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    """{
                        "@type": "JobPosting",
                        "title": "Senior Backend Engineer",
                        "description": "<p>Build our platform.</p>",
                        "datePosted": "2026-08-01",
                        "employmentType": "Full-Time"
                    }"""
                ),
            )
        )

        adapter = JobviteAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "abc123"
        assert posting.title == "Senior Backend Engineer"
        assert posting.location_raw == "United States"
        assert posting.employment_type_raw == "Full-Time"
        assert "Build our platform" in posting.description_html
        assert posting.salary_source == SalarySource.NONE

    @respx.mock
    def test_extracts_structured_salary_when_published(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    """{
                        "@type": "JobPosting",
                        "title": "Senior Backend Engineer",
                        "description": "<p>Build our platform.</p>",
                        "baseSalary": {
                            "@type": "MonetaryAmount",
                            "currency": "USD",
                            "value": {"@type": "QuantitativeValue", "minValue": "170000", "maxValue": "210000", "unitText": "YEAR"}
                        }
                    }"""
                ),
            )
        )

        adapter = JobviteAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert len(postings) == 1
        posting = postings[0]
        assert posting.salary_min == 170000
        assert posting.salary_max == 210000
        assert posting.salary_currency == "USD"
        assert posting.salary_period == "year"
        assert posting.salary_source == SalarySource.STRUCTURED

    @respx.mock
    def test_empty_salary_strings_are_not_treated_as_structured(self, http_client):
        # Observed live: unpublished salary still sends the baseSalary object, just with every
        # value as an empty string rather than the field being absent.
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    """{
                        "@type": "JobPosting",
                        "title": "Senior Backend Engineer",
                        "description": "<p>Build our platform.</p>",
                        "baseSalary": {
                            "@type": "MonetaryAmount",
                            "currency": "",
                            "value": {"@type": "QuantitativeValue", "minValue": "", "maxValue": "", "unitText": ""}
                        }
                    }"""
                ),
            )
        )

        adapter = JobviteAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert postings[0].salary_source == SalarySource.NONE
        assert postings[0].salary_min is None

    @respx.mock
    def test_ignores_non_jobposting_json_ld_blocks(self, http_client):
        # Detail pages can carry other ld+json blocks (breadcrumbs, organization, ...) — only the
        # one typed JobPosting should be used.
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    json_ld="""{"@type": "JobPosting", "title": "Senior Backend Engineer", "description": "<p>Real.</p>"}""",
                    extra_blocks='<script type="application/ld+json">{"@type": "Organization", "name": "Acme"}</script>',
                ),
            )
        )

        adapter = JobviteAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert len(postings) == 1
        assert "Real." in postings[0].description_html

    @respx.mock
    def test_detail_missing_json_ld_is_skipped_not_fatal(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, text="<html><body>No data here.</body></html>")
        )

        adapter = JobviteAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings == []

    @respx.mock
    def test_list_http_error_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(500))
        adapter = JobviteAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_multi_node_location_whitespace_is_collapsed(self, http_client):
        # Observed live: a location cell split across text nodes (e.g. "Stockholm," and "Sweden"
        # on separate lines in the source HTML) leaves embedded newlines/indentation that
        # get_text(strip=True) alone doesn't collapse.
        list_html = """
        <html><body>
            <table class="jv-job-list"><tbody><tr>
                <td class="jv-job-list-name"><a href="/acme/job/abc123">Senior Backend Engineer</a></td>
                <td class="jv-job-list-location">
                    Stockholm,
                    Sweden
                </td>
            </tr></tbody></table>
        </body></html>
        """
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=list_html))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    """{"@type": "JobPosting", "title": "Senior Backend Engineer", "description": "<p>Role.</p>"}"""
                ),
            )
        )

        adapter = JobviteAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings[0].location_raw == "Stockholm, Sweden"


class TestJazzHRAdapter:
    LIST_URL = "https://acme.applytojob.com/apply/jobs/"
    DETAIL_URL = "https://acme.applytojob.com/apply/jobs/details/abc123"

    LIST_HTML = """
    <html><body>
        <table id="jobs_table">
            <tbody>
                <tr class="resumator_department_heading"><td colspan="3">Engineering</td></tr>
                <tr id="row_job_1">
                    <td><a class="job_title_link" href="/apply/jobs/details/abc123?&amp;">Senior Backend Engineer</a></td>
                    <td>Remote - US</td>
                </tr>
                <tr class="resumator_department_heading"><td colspan="3">Sales</td></tr>
                <tr id="row_job_2">
                    <td><a class="job_title_link" href="/apply/jobs/details/xyz789?&amp;">Account Executive</a></td>
                    <td>Chicago, IL</td>
                </tr>
            </tbody>
        </table>
    </body></html>
    """

    @staticmethod
    def detail_html(json_ld: str) -> str:
        return f"""
        <html><head>
        <script type="application/ld+json">{{"@type": "Organization", "name": "Acme"}}</script>
        <script type="application/ld+json">{json_ld}</script>
        </head><body>Detail page</body></html>
        """

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    """{
                        "@type": "JobPosting",
                        "title": "Senior Backend Engineer",
                        "description": "<p>Build our platform.</p>",
                        "datePosted": "2026-08-01",
                        "employmentType": "FULL_TIME",
                        "baseSalary": {
                            "@type": "MonetaryAmount",
                            "currency": "USD",
                            "value": {"@type": "QuantitativeValue", "minValue": 180000, "maxValue": 220000, "unitText": "YEAR"}
                        }
                    }"""
                ),
            )
        )

        adapter = JazzHRAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "abc123"
        assert posting.title == "Senior Backend Engineer"
        assert posting.location_raw == "Remote - US"
        assert posting.employment_type_raw == "FULL_TIME"
        assert "Build our platform" in posting.description_html
        assert posting.salary_min == 180000
        assert posting.salary_max == 220000
        assert posting.salary_currency == "USD"
        assert posting.salary_period == "year"
        assert posting.salary_source == SalarySource.STRUCTURED

    @respx.mock
    def test_job_id_strips_trailing_query_string(self, http_client):
        # Observed live (iManage): JazzHR list-page hrefs carry a trailing "?&" with no real
        # query params — the job id must come from the path, not a naive last-segment split.
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.detail_html(
                    """{"@type": "JobPosting", "title": "Senior Backend Engineer", "description": "<p>Role.</p>"}"""
                ),
            )
        )
        adapter = JazzHRAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings[0].source_job_id == "abc123"

    @respx.mock
    def test_detail_missing_json_ld_falls_back_to_the_page_html(self, http_client):
        # Observed live (iManage): some postings' detail pages only carry the Organization
        # ld+json block, with no JobPosting block at all — the rendered page still has the full
        # description, so the posting must not be silently dropped.
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text='<html><head><script type="application/ld+json">{"@type": "Organization"}</script></head>'
                '<body><h1 class="job_title">Senior Backend Engineer</h1>'
                '<div class="job_description"><p>Build our platform. $180,000 - $220,000.</p></div></body></html>',
            )
        )
        adapter = JazzHRAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert len(postings) == 1
        assert postings[0].source_job_id == "abc123"
        assert postings[0].title == "Senior Backend Engineer"
        assert postings[0].location_raw == "Remote - US"
        assert "Build our platform" in postings[0].description_html

    @respx.mock
    def test_detail_with_neither_json_ld_nor_description_is_skipped_not_fatal(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(200, text=self.LIST_HTML))
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                text='<html><head><script type="application/ld+json">{"@type": "Organization"}</script></head></html>',
            )
        )
        adapter = JazzHRAdapter(http_client)
        assert list(adapter.fetch_postings("acme")) == []

    @respx.mock
    def test_list_http_error_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(500))
        adapter = JazzHRAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_no_jobs_table_returns_empty(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(200, text="<html><body>No board here.</body></html>")
        )
        adapter = JazzHRAdapter(http_client)
        assert list(adapter.fetch_postings("acme")) == []


class TestICIMSAdapter:
    SEARCH_URL = "https://uscareers-acme.icims.com/jobs/search"
    DETAIL_URL = "https://uscareers-acme.icims.com/jobs/101/senior-backend-engineer/job"

    @staticmethod
    def row(job_id: str, title: str, location: str) -> str:
        slug = title.lower().replace(" ", "-")
        return f"""
        <div class="row">
            <div class="col-xs-6 header left">
                <span class="sr-only field-label">Location</span>
                <span>{location}</span>
            </div>
            <div class="col-xs-12 title">
                <a class="iCIMS_Anchor" href="https://uscareers-acme.icims.com/jobs/{job_id}/{slug}/job?in_iframe=1"
                   title="{job_id} - {title}"><span class="sr-only field-label">Title</span><h3>{title}</h3></a>
            </div>
        </div>
        """

    @classmethod
    def list_page(cls, rows: list[str], page: int, of: int) -> str:
        return f"""<html><body><div class="container-fluid iCIMS_JobsTable">{"".join(rows)}</div>
        <div class="iCIMS_Paging">Page {page} of {of}</div></body></html>"""

    @staticmethod
    def detail_page(title: str, extra: str = "") -> str:
        return f"""<html><head><script type="application/ld+json">{{
            "@type": "JobPosting", "title": "{title}",
            "description": "<p>Build our platform.</p>", "datePosted": "2026-09-01T04:00:00.000Z",
            "employmentType": "FULL_TIME", "jobLocationType": "TELECOMMUTE"{extra}
        }}</script></head><body></body></html>"""

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        respx.get(self.SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.list_page(
                    [
                        self.row(
                            "101",
                            "Senior Backend Engineer",
                            "US-Remote-Remote | US-CA-San Francisco",
                        ),
                        self.row("102", "Account Executive", "US-IL-Chicago"),
                    ],
                    1,
                    1,
                ),
            )
        )
        salary = ', "baseSalary": {"currency": "USD", "value": {"minValue": 180000, "maxValue": 220000, "unitText": "YEAR"}}'
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200, text=self.detail_page("Senior Backend Engineer", salary)
            )
        )

        postings = list(ICIMSAdapter(http_client).fetch_postings("uscareers-acme"))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "101"
        assert posting.title == "Senior Backend Engineer"
        assert posting.location_raw == "US-Remote-Remote | US-CA-San Francisco"
        assert posting.posting_url == self.DETAIL_URL
        assert posting.employment_type_raw == "FULL_TIME"
        assert posting.workplace_type == WorkplaceType.REMOTE
        assert "Build our platform" in posting.description_html
        assert (posting.salary_min, posting.salary_max, posting.salary_source) == (
            180000,
            220000,
            SalarySource.STRUCTURED,
        )

    @respx.mock
    def test_pages_through_until_the_reported_page_count(self, http_client):
        pages = {
            "0": self.list_page(
                [self.row("101", "Senior Backend Engineer", "US-Remote-Remote")], 1, 2
            ),
            "1": self.list_page([self.row("202", "Senior Data Engineer", "US-TX-Remote")], 2, 2),
        }
        requested = []

        def list_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params.get("in_iframe") == "1"
            requested.append(request.url.params.get("pr"))
            return httpx.Response(200, text=pages[request.url.params.get("pr")])

        respx.get(self.SEARCH_URL).mock(side_effect=list_handler)
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, text=self.detail_page("Senior Backend Engineer"))
        )
        respx.get("https://uscareers-acme.icims.com/jobs/202/senior-data-engineer/job").mock(
            return_value=httpx.Response(200, text=self.detail_page("Senior Data Engineer"))
        )

        postings = list(ICIMSAdapter(http_client).fetch_postings("uscareers-acme"))

        assert requested == ["0", "1"]
        assert [p.source_job_id for p in postings] == ["101", "202"]

    @respx.mock
    def test_detail_without_json_ld_is_skipped_not_fatal(self, http_client):
        respx.get(self.SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                text=self.list_page(
                    [self.row("101", "Senior Backend Engineer", "US-Remote-Remote")], 1, 1
                ),
            )
        )
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, text="<html><body>Gone.</body></html>")
        )
        assert list(ICIMSAdapter(http_client).fetch_postings("uscareers-acme")) == []

    @respx.mock
    def test_list_http_error_raises_adapter_error(self, http_client):
        respx.get(self.SEARCH_URL).mock(return_value=httpx.Response(500))
        with pytest.raises(AdapterError):
            list(ICIMSAdapter(http_client).fetch_postings("uscareers-acme"))

    @respx.mock
    def test_portal_with_no_listings_returns_empty(self, http_client):
        respx.get(self.SEARCH_URL).mock(
            return_value=httpx.Response(200, text="<html><body>Search jobs</body></html>")
        )
        assert list(ICIMSAdapter(http_client).fetch_postings("uscareers-acme")) == []


class FakeRenderer:
    """Stands in for the real Playwright-backed renderer in tests — see EsriAdapter.__init__."""

    def __init__(self, text: str = "Full rendered description.", raise_for: set[str] | None = None):
        self.text = text
        self.raise_for = raise_for or set()
        self.rendered_urls: list[str] = []
        self.closed = False

    def render(self, url: str) -> str:
        self.rendered_urls.append(url)
        if url in self.raise_for:
            raise RuntimeError("simulated render failure")
        return self.text

    def close(self) -> None:
        self.closed = True


def esri_hit(
    title: str, job_id: str, job_title: str | None = None, locations: str | None = None
) -> dict:
    meta = {}
    if job_title is not None:
        meta["JobTitle"] = job_title
    if locations is not None:
        meta["locations"] = locations
    return {
        "doc": {
            "displayurl": f"https://www.esri.com/careers/{job_id}",
            "title": title,
            "metaFields": meta,
        }
    }


class TestEsriAdapter:
    SEARCH_URL = "https://esearchapi.esri.com/search"

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        respx.post(self.SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "search": {
                        "count": 2,
                        "hits": [
                            esri_hit(
                                "Software Development Engineer II Job | Esri Career Opportunity",
                                "1001",
                                job_title="Software Development Engineer II",
                                locations="Redlands-CA",
                            ),
                            esri_hit(
                                "Account Executive Job | Esri Career Opportunity",
                                "1002",
                                job_title="Account Executive",
                            ),
                        ],
                    }
                },
            )
        )
        renderer = FakeRenderer(text="Full job description text.")
        adapter = EsriAdapter(http_client, renderer=renderer)
        postings = list(adapter.fetch_postings("esri"))

        assert len(renderer.rendered_urls) == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "1001"
        assert posting.title == "Software Development Engineer II"
        assert posting.location_raw == "Redlands, CA"
        assert posting.description_text == "Full job description text."
        # An injected renderer is caller-owned — the adapter doesn't close it.
        assert renderer.closed is False

    @respx.mock
    def test_falls_back_to_stripped_title_when_job_title_metafield_missing(self, http_client):
        respx.post(self.SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "search": {
                        "count": 1,
                        "hits": [
                            esri_hit(
                                "Senior Software Engineer Job | Esri Career Opportunity", "2001"
                            )
                        ],
                    }
                },
            )
        )
        adapter = EsriAdapter(http_client, renderer=FakeRenderer())
        postings = list(adapter.fetch_postings("esri"))
        assert postings[0].title == "Senior Software Engineer"

    @respx.mock
    def test_list_valued_metafield_does_not_crash(self, http_client):
        # Observed live elsewhere (Greenhouse): a metadata field can come back as a list instead
        # of a bare string.
        hit = esri_hit(
            "Software Engineer Job | Esri Career Opportunity", "3001", job_title="Software Engineer"
        )
        hit["doc"]["metaFields"]["locations"] = ["Redlands-CA"]
        respx.post(self.SEARCH_URL).mock(
            return_value=httpx.Response(200, json={"search": {"count": 1, "hits": [hit]}})
        )
        adapter = EsriAdapter(http_client, renderer=FakeRenderer())
        postings = list(adapter.fetch_postings("esri"))
        assert postings[0].location_raw == "Redlands, CA"

    @respx.mock
    def test_pagination_stops_at_reported_count(self, http_client, monkeypatch):
        import jobscan.adapters.esri as esri_module

        monkeypatch.setattr(esri_module, "PAGE_SIZE", 1)

        route = respx.post(self.SEARCH_URL)
        route.side_effect = [
            httpx.Response(
                200,
                json={
                    "search": {
                        "count": 2,
                        "hits": [
                            esri_hit(
                                "Software Engineer I Job | Esri Career Opportunity",
                                "1",
                                job_title="Software Engineer I",
                            )
                        ],
                    }
                },
            ),
            httpx.Response(
                200,
                json={
                    "search": {
                        "count": 2,
                        "hits": [
                            esri_hit(
                                "Software Engineer II Job | Esri Career Opportunity",
                                "2",
                                job_title="Software Engineer II",
                            )
                        ],
                    }
                },
            ),
        ]
        adapter = EsriAdapter(http_client, renderer=FakeRenderer())
        postings = list(adapter.fetch_postings("esri"))

        assert route.call_count == 2
        assert len(postings) == 2

    @respx.mock
    def test_render_failure_is_skipped_not_fatal(self, http_client):
        respx.post(self.SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "search": {
                        "count": 1,
                        "hits": [
                            esri_hit(
                                "Software Engineer Job | Esri Career Opportunity",
                                "9001",
                                job_title="Software Engineer",
                            )
                        ],
                    }
                },
            )
        )
        renderer = FakeRenderer(raise_for={"https://www.esri.com/careers/9001"})
        adapter = EsriAdapter(http_client, renderer=renderer)
        postings = list(adapter.fetch_postings("esri"))
        assert postings == []

    @respx.mock
    def test_search_http_error_raises_adapter_error(self, http_client):
        respx.post(self.SEARCH_URL).mock(return_value=httpx.Response(500))
        adapter = EsriAdapter(http_client, renderer=FakeRenderer())
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("esri"))

    @respx.mock
    def test_owned_renderer_is_closed_after_fetch(self, http_client, monkeypatch):
        import jobscan.adapters.esri as esri_module

        respx.post(self.SEARCH_URL).mock(
            return_value=httpx.Response(200, json={"search": {"count": 0, "hits": []}})
        )

        created = {}

        class FakeOwnedRenderer(FakeRenderer):
            def __init__(self):
                super().__init__()
                created["instance"] = self

        monkeypatch.setattr(esri_module, "_PlaywrightRenderer", FakeOwnedRenderer)
        adapter = EsriAdapter(http_client)  # no renderer injected -> adapter creates + owns one
        list(adapter.fetch_postings("esri"))
        assert created["instance"].closed is True


class TestSmartRecruitersAdapter:
    LIST_URL = "https://api.smartrecruiters.com/v1/companies/acme/postings"
    DETAIL_URL = "https://api.smartrecruiters.com/v1/companies/acme/postings/sr-1"

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles_with_compensation(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "totalFound": 2,
                    "content": [
                        {"id": "sr-1", "name": "Senior Backend Engineer"},
                        {"id": "sr-2", "name": "Account Executive"},
                    ],
                },
            )
        )
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "sr-1",
                    "name": "Senior Backend Engineer",
                    "location": {"fullLocation": "Remote, US", "remote": True},
                    "department": {"label": "Engineering"},
                    "typeOfEmployment": {"label": "Full-time"},
                    "releasedDate": "2026-08-01T00:00:00.000Z",
                    "postingUrl": "https://jobs.smartrecruiters.com/acme/sr-1",
                    "applyUrl": "https://jobs.smartrecruiters.com/acme/sr-1/apply",
                    "jobAd": {
                        "sections": {
                            "jobDescription": {
                                "title": "Job Description",
                                "text": "<p>Build our platform.</p>",
                            },
                            "qualifications": {
                                "title": "Qualifications",
                                "text": "<p>5+ years backend.</p>",
                            },
                        }
                    },
                    "compensation": {
                        "min": 160000,
                        "max": 200000,
                        "currency": "USD",
                        "period": "YEARLY",
                    },
                },
            )
        )

        adapter = SmartRecruitersAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "sr-1"
        assert posting.title == "Senior Backend Engineer"
        assert posting.location_raw == "Remote, US"
        assert posting.workplace_type == WorkplaceType.REMOTE
        assert posting.department == "Engineering"
        assert posting.employment_type_raw == "Full-time"
        assert "Build our platform" in posting.description_html
        assert "5+ years backend" in posting.description_html
        assert posting.posting_url == "https://jobs.smartrecruiters.com/acme/sr-1"
        assert posting.apply_url == "https://jobs.smartrecruiters.com/acme/sr-1/apply"
        assert posting.salary_min == 160000
        assert posting.salary_max == 200000
        assert posting.salary_currency == "USD"
        assert posting.salary_period == "year"
        assert posting.salary_source == SalarySource.STRUCTURED

    @respx.mock
    def test_hourly_compensation_maps_to_hour_period(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"totalFound": 1, "content": [{"id": "sr-1", "name": "Backend Engineer"}]}
            )
        )
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "sr-1",
                    "name": "Backend Engineer (Hybrid)",
                    "compensation": {
                        "min": 45.0,
                        "max": 60.0,
                        "currency": "USD",
                        "period": "HOURLY",
                    },
                },
            )
        )
        adapter = SmartRecruitersAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings[0].salary_period == "hour"

    @respx.mock
    def test_missing_compensation_leaves_salary_source_none(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"totalFound": 1, "content": [{"id": "sr-1", "name": "Backend Engineer"}]}
            )
        )
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, json={"id": "sr-1", "name": "Backend Engineer"})
        )
        adapter = SmartRecruitersAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings[0].salary_source == SalarySource.NONE
        assert postings[0].salary_min is None

    @respx.mock
    def test_board_id_query_string_is_forwarded_as_list_filters(self, http_client):
        seen = []

        def list_handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.params.get("country"))
            return httpx.Response(
                200, json={"totalFound": 1, "content": [{"id": "sr-1", "name": "Backend Engineer"}]}
            )

        respx.get(self.LIST_URL).mock(side_effect=list_handler)
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, json={"id": "sr-1", "name": "Backend Engineer"})
        )

        adapter = SmartRecruitersAdapter(http_client)
        postings = list(adapter.fetch_postings("acme?country=us"))

        assert seen == ["us"]
        assert detail_route.call_count == 1
        assert postings[0].source_job_id == "sr-1"

    @respx.mock
    def test_pagination_follows_offset_until_short_page(self, http_client, monkeypatch):
        import jobscan.adapters.smartrecruiters as smartrecruiters_module

        monkeypatch.setattr(smartrecruiters_module, "PAGE_SIZE", 2)

        def make_brief(n: int) -> dict:
            return {"id": f"sr-{n}", "name": f"Software Engineer {n}"}

        list_route = respx.get(self.LIST_URL)
        list_route.side_effect = [
            httpx.Response(200, json={"totalFound": 3, "content": [make_brief(1), make_brief(2)]}),
            httpx.Response(200, json={"totalFound": 3, "content": [make_brief(3)]}),
        ]
        respx.get(url__regex=r".*/postings/sr-\d$").mock(
            return_value=httpx.Response(200, json={"id": "sr-x", "name": "Software Engineer"})
        )

        adapter = SmartRecruitersAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert list_route.call_count == 2
        assert len(postings) == 3

    @respx.mock
    def test_detail_fetch_failure_is_skipped_not_fatal(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "totalFound": 1,
                    "content": [{"id": "sr-1", "name": "Senior Backend Engineer"}],
                },
            )
        )
        respx.get(self.DETAIL_URL).mock(return_value=httpx.Response(404))

        adapter = SmartRecruitersAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings == []

    @respx.mock
    def test_unexpected_list_shape_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(200, json={"content": "not-a-list"})
        )
        adapter = SmartRecruitersAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_list_http_error_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(500))
        adapter = SmartRecruitersAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_network_error_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(side_effect=httpx.ConnectTimeout("timed out"))
        adapter = SmartRecruitersAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))


def avature_detail_html(
    job_id: str, job_type: str = "Full-time", field_of_work: str = "Software"
) -> str:
    return f"""
    <article class="article article--details">
      <div class="article__content__view">
        <div class="article__content__view__field">
          <div class="article__content__view__field__label">Job ID</div>
          <div class="article__content__view__field__value">{job_id}</div>
        </div>
        <div class="article__content__view__field">
          <div class="article__content__view__field__label">Job type</div>
          <div class="article__content__view__field__value">{job_type}</div>
        </div>
        <div class="article__content__view__field">
          <div class="article__content__view__field__label">Field of work</div>
          <div class="article__content__view__field__value">{field_of_work}</div>
        </div>
        <div class="article__content__view__field">
          <div class="article__content__view__field__label">Posted since</div>
          <div class="article__content__view__field__value">01-Oct-2026</div>
        </div>
        <div class="article__content__view__field">
          <div class="article__content__view__field__label">Location(s)</div>
          <div class="article__content__view__field__value">
            <ul class="list--locations"><li>Seattle, WA, USA</li><li>Remote, USA</li></ul>
          </div>
        </div>
      </div>
    </article>
    <article class="article article--details">
      <div class="article__content__view"><p>Build great backend systems.</p></div>
    </article>
    """


class TestAvatureAdapter:
    BOARD_ID = "jobs.example.com/en_US/externaljobs"
    LIST_URL = "https://jobs.example.com/en_US/externaljobs/SearchJobs/"
    DETAIL_URL = "https://jobs.example.com/en_US/externaljobs/JobDetail/1001"

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                text="""
                <article class="article article--result">
                  <div class="article__header__text__title"><a href="https://jobs.example.com/en_US/externaljobs/JobDetail/1001">Senior Backend Engineer</a></div>
                  <span class="list-item-location">Remote - US</span>
                </article>
                <article class="article article--result">
                  <div class="article__header__text__title"><a href="https://jobs.example.com/en_US/externaljobs/JobDetail/1002">Account Executive</a></div>
                  <span class="list-item-location">New York</span>
                </article>
                """,
            )
        )
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, text=avature_detail_html("1001"))
        )

        adapter = AvatureAdapter(http_client)
        postings = list(adapter.fetch_postings(self.BOARD_ID))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "1001"
        assert posting.title == "Senior Backend Engineer"
        assert posting.location_raw == "Seattle, WA, USA; Remote, USA"
        assert posting.employment_type_raw == "Full-time"
        assert posting.department == "Software"
        assert posting.published_at == "2026-10-01"
        assert "Build great backend systems" in posting.description_html
        assert (
            posting.apply_url
            == "https://jobs.example.com/en_US/externaljobs/ApplicationMethods?folderId=1001"
        )
        assert posting.salary_source == SalarySource.NONE

    @respx.mock
    def test_pagination_stops_within_first_concurrent_batch(self, http_client, monkeypatch):
        # List pages are fetched CONCURRENCY-at-a-time (this tenant's hard-coded page size of 6
        # means a real board needs hundreds of sequential round trips otherwise — see the module
        # docstring). The mock is offset-aware (keyed by the real `folderOffset` query param)
        # rather than a fixed-order list, since a batch fires several requests at once and their
        # completion order isn't guaranteed. Real items exist only at offsets 0 and 2 (3 items
        # total, PAGE_SIZE=2) — every other offset in the first batch comes back empty, exactly
        # like the real board past its real end — so the whole board resolves within one batch.
        import jobscan.adapters.avature as avature_module

        monkeypatch.setattr(avature_module, "PAGE_SIZE", 2)

        def make_article(job_id: str) -> str:
            return f"""
            <article class="article article--result">
              <div class="article__header__text__title"><a href="https://jobs.example.com/en_US/externaljobs/JobDetail/{job_id}">Software Engineer {job_id}</a></div>
              <span class="list-item-location">Remote</span>
            </article>
            """

        pages_by_offset = {0: make_article("1") + make_article("2"), 2: make_article("3")}

        def list_handler(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params.get("folderOffset", "0"))
            return httpx.Response(200, text=pages_by_offset.get(offset, ""))

        list_route = respx.get(self.LIST_URL).mock(side_effect=list_handler)
        respx.get(url__regex=r".*/JobDetail/\d$").mock(
            return_value=httpx.Response(200, text=avature_detail_html("x"))
        )

        adapter = AvatureAdapter(http_client)
        postings = list(adapter.fetch_postings(self.BOARD_ID))

        assert list_route.call_count == avature_module.CONCURRENCY
        assert len(postings) == 3

    @respx.mock
    def test_pagination_advances_past_a_full_batch(self, http_client, monkeypatch):
        # The real end lies beyond the first batch's span (CONCURRENCY * PAGE_SIZE), so a second
        # round of concurrent requests must be issued starting at the next offset.
        import jobscan.adapters.avature as avature_module

        monkeypatch.setattr(avature_module, "PAGE_SIZE", 2)
        monkeypatch.setattr(avature_module, "CONCURRENCY", 2)

        def make_article(job_id: str) -> str:
            return f"""
            <article class="article article--result">
              <div class="article__header__text__title"><a href="https://jobs.example.com/en_US/externaljobs/JobDetail/{job_id}">Software Engineer {job_id}</a></div>
              <span class="list-item-location">Remote</span>
            </article>
            """

        # Batch 1 covers offsets 0, 2 (both full pages); batch 2 covers offsets 4, 6 (the real
        # end — a short page — is at offset 6).
        pages_by_offset = {
            0: make_article("1") + make_article("2"),
            2: make_article("3") + make_article("4"),
            4: make_article("5") + make_article("6"),
            6: make_article("7"),
        }

        def list_handler(request: httpx.Request) -> httpx.Response:
            offset = int(request.url.params.get("folderOffset", "0"))
            return httpx.Response(200, text=pages_by_offset.get(offset, ""))

        list_route = respx.get(self.LIST_URL).mock(side_effect=list_handler)
        respx.get(url__regex=r".*/JobDetail/\d$").mock(
            return_value=httpx.Response(200, text=avature_detail_html("x"))
        )

        adapter = AvatureAdapter(http_client)
        postings = list(adapter.fetch_postings(self.BOARD_ID))

        assert list_route.call_count == 4  # two full batches of CONCURRENCY=2
        assert len(postings) == 7

    @respx.mock
    def test_detail_fetch_failure_is_skipped_not_fatal(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                text="""
                <article class="article article--result">
                  <div class="article__header__text__title"><a href="https://jobs.example.com/en_US/externaljobs/JobDetail/1001">Senior Backend Engineer</a></div>
                  <span class="list-item-location">Remote - US</span>
                </article>
                """,
            )
        )
        respx.get(self.DETAIL_URL).mock(return_value=httpx.Response(404))

        adapter = AvatureAdapter(http_client)
        postings = list(adapter.fetch_postings(self.BOARD_ID))
        assert postings == []

    @respx.mock
    def test_board_id_query_string_is_forwarded_as_search_filters(self, http_client):
        # A tenant's own search-form filters (opaque field/option ids) ride along in board_id and
        # must reach the server on every list request, repeated keys included — while every URL
        # the adapter builds itself uses only the portal part before the "?".
        seen = []

        def list_handler(request: httpx.Request) -> httpx.Response:
            seen.append(
                (request.url.params.get_list("42386[]"), request.url.params.get_list("42389[]"))
            )
            return httpx.Response(
                200,
                text="""
                <article class="article article--result">
                  <div class="article__header__text__title"><a href="https://jobs.example.com/en_US/externaljobs/JobDetail/1001">Senior Backend Engineer</a></div>
                  <span class="list-item-location">Remote - US</span>
                </article>
                """,
            )

        respx.get(self.LIST_URL).mock(side_effect=list_handler)
        respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(200, text=avature_detail_html("1001"))
        )

        adapter = AvatureAdapter(http_client)
        postings = list(
            adapter.fetch_postings(f"{self.BOARD_ID}?42386[]=812209&42389[]=102127&42389[]=102122")
        )

        assert seen and all(s == (["812209"], ["102127", "102122"]) for s in seen)
        assert (
            postings[0].apply_url
            == "https://jobs.example.com/en_US/externaljobs/ApplicationMethods?folderId=1001"
        )

    @respx.mock
    def test_list_http_error_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(500))
        adapter = AvatureAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings(self.BOARD_ID))

    @respx.mock
    def test_network_error_raises_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(side_effect=httpx.ConnectTimeout("timed out"))
        adapter = AvatureAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings(self.BOARD_ID))


def rippling_next_data_html(build_id: str) -> str:
    import json as _json

    return f'<html><body><script id="__NEXT_DATA__" type="application/json">{_json.dumps({"buildId": build_id})}</script></body></html>'


def rippling_jobs_page(items: list[dict], page: int = 0, total_pages: int = 1) -> dict:
    return {
        "pageProps": {
            "dehydratedState": {
                "queries": [
                    {
                        "queryKey": ["board", "acme", "job-posts", False, {"page": page}],
                        "state": {
                            "data": {"items": items, "page": page, "totalPages": total_pages}
                        },
                    }
                ]
            }
        }
    }


def rippling_job_detail(job_post: dict) -> dict:
    return {"pageProps": {"apiData": {"jobPost": job_post}}}


class TestRipplingAdapter:
    BOARD_URL = "https://ats.rippling.com/acme/jobs"
    DATA_URL = "https://ats.rippling.com/_next/data/BUILD123/en-GB/acme/jobs.json"
    DETAIL_URL = "https://ats.rippling.com/_next/data/BUILD123/en-GB/acme/jobs/job-1.json"

    @respx.mock
    def test_fetches_detail_only_for_engineering_titles(self, http_client):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text=rippling_next_data_html("BUILD123"))
        )
        respx.get(self.DATA_URL).mock(
            return_value=httpx.Response(
                200,
                json=rippling_jobs_page(
                    [
                        {"id": "job-1", "name": "Senior Backend Engineer"},
                        {"id": "job-2", "name": "Account Executive"},
                    ]
                ),
            )
        )
        detail_route = respx.get(self.DETAIL_URL).mock(
            return_value=httpx.Response(
                200,
                json=rippling_job_detail(
                    {
                        "uuid": "job-1",
                        "name": "Senior Backend Engineer",
                        "description": {
                            "company": "<p>About us.</p>",
                            "role": "<p>Build things.</p>",
                        },
                        "workLocations": ["Remote - US"],
                        "department": {"name": "Engineering"},
                        "employmentType": {"id": "Salaried, full-time", "label": "SALARIED_FT"},
                        "createdOn": "2026-09-01T00:00:00-07:00",
                        "url": "https://ats.rippling.com/acme/jobs/job-1",
                    }
                ),
            )
        )

        adapter = RipplingAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))

        assert detail_route.call_count == 1
        assert len(postings) == 1
        posting = postings[0]
        assert posting.source_job_id == "job-1"
        assert posting.title == "Senior Backend Engineer"
        assert posting.location_raw == "Remote - US"
        assert posting.employment_type_raw == "Salaried, full-time"
        assert posting.department == "Engineering"
        assert "About us" in posting.description_html
        assert "Build things" in posting.description_html
        assert posting.posting_url == "https://ats.rippling.com/acme/jobs/job-1"
        assert posting.published_at == "2026-09-01T00:00:00-07:00"
        assert posting.salary_source == SalarySource.NONE

    def _detail_with_pay(self, pay_range_details: list[dict]) -> dict:
        return rippling_job_detail(
            {
                "uuid": "job-1",
                "name": "Senior Software Engineer",
                "description": {"role": "<p>C# and .NET.</p>"},
                "workLocations": ["Chicago, IL", "Remote (United States)"],
                "url": "https://ats.rippling.com/acme/jobs/job-1",
                "payRangeDetails": pay_range_details,
            }
        )

    def _crawl_one(self, http_client, detail: dict):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text=rippling_next_data_html("BUILD123"))
        )
        respx.get(self.DATA_URL).mock(
            return_value=httpx.Response(
                200, json=rippling_jobs_page([{"id": "job-1", "name": "Senior Software Engineer"}])
            )
        )
        respx.get(self.DETAIL_URL).mock(return_value=httpx.Response(200, json=detail))
        return next(iter(RipplingAdapter(http_client).fetch_postings("acme")))

    @respx.mock
    def test_structured_pay_bands_are_read_preferring_the_remote_one(self, http_client):
        # Shape observed live on InRule's board: the bands appear nowhere in the description, so
        # ignoring them failed every posting as "no salary published".
        posting = self._crawl_one(
            http_client,
            self._detail_with_pay(
                [
                    {
                        "location": "Acme Chicago",
                        "currency": "USD",
                        "frequency": "YEAR",
                        "rangeStart": 160000,
                        "rangeEnd": 200000,
                        "isRemote": False,
                    },
                    {
                        "location": "Remote (United States)",
                        "currency": "USD",
                        "frequency": "YEAR",
                        "rangeStart": 150000,
                        "rangeEnd": 180000,
                        "isRemote": True,
                    },
                ]
            ),
        )
        assert (
            posting.salary_min,
            posting.salary_max,
            posting.salary_currency,
            posting.salary_period,
        ) == (150000, 180000, "USD", "year")
        assert posting.salary_source == SalarySource.STRUCTURED

    @respx.mock
    def test_without_a_remote_band_the_highest_paying_band_is_used(self, http_client):
        posting = self._crawl_one(
            http_client,
            self._detail_with_pay(
                [
                    {
                        "location": "Austin",
                        "currency": "USD",
                        "frequency": "YEAR",
                        "rangeStart": 140000,
                        "rangeEnd": 170000,
                    },
                    {
                        "location": "New York",
                        "currency": "USD",
                        "frequency": "YEAR",
                        "rangeStart": 160000,
                        "rangeEnd": 210000,
                    },
                ]
            ),
        )
        assert (posting.salary_min, posting.salary_max) == (160000, 210000)

    @respx.mock
    def test_monthly_bands_are_annualized_and_empty_bands_ignored(self, http_client):
        posting = self._crawl_one(
            http_client,
            self._detail_with_pay(
                [
                    {
                        "location": "Remote",
                        "currency": "USD",
                        "frequency": "MONTH",
                        "rangeStart": 12500,
                        "rangeEnd": 15000,
                        "isRemote": True,
                    },
                ]
            ),
        )
        assert (posting.salary_min, posting.salary_max, posting.salary_period) == (
            150000,
            180000,
            "year",
        )
        empty = self._crawl_one(
            http_client, self._detail_with_pay([{"location": "Remote", "isRemote": True}])
        )
        assert empty.salary_source == SalarySource.NONE and empty.salary_max is None

    @respx.mock
    def test_pagination_follows_page_until_total_pages(self, http_client):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text=rippling_next_data_html("BUILD123"))
        )
        data_route = respx.get(self.DATA_URL)
        data_route.side_effect = [
            httpx.Response(
                200,
                json=rippling_jobs_page(
                    [{"id": "job-1", "name": "Account Executive"}], page=0, total_pages=2
                ),
            ),
            httpx.Response(
                200,
                json=rippling_jobs_page(
                    [{"id": "job-2", "name": "Account Manager"}], page=1, total_pages=2
                ),
            ),
        ]

        adapter = RipplingAdapter(http_client)
        list(adapter.fetch_postings("acme"))

        assert data_route.call_count == 2

    @respx.mock
    def test_missing_build_id_raises_adapter_error(self, http_client):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text="<html><body>no next data here</body></html>")
        )
        adapter = RipplingAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_missing_job_posts_query_raises_adapter_error(self, http_client):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text=rippling_next_data_html("BUILD123"))
        )
        respx.get(self.DATA_URL).mock(
            return_value=httpx.Response(
                200, json={"pageProps": {"dehydratedState": {"queries": []}}}
            )
        )
        adapter = RipplingAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_detail_fetch_failure_is_skipped_not_fatal(self, http_client):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text=rippling_next_data_html("BUILD123"))
        )
        respx.get(self.DATA_URL).mock(
            return_value=httpx.Response(
                200, json=rippling_jobs_page([{"id": "job-1", "name": "Backend Engineer"}])
            )
        )
        respx.get(self.DETAIL_URL).mock(return_value=httpx.Response(404))

        adapter = RipplingAdapter(http_client)
        postings = list(adapter.fetch_postings("acme"))
        assert postings == []

    @respx.mock
    def test_board_page_http_error_raises_adapter_error(self, http_client):
        respx.get(self.BOARD_URL).mock(return_value=httpx.Response(500))
        adapter = RipplingAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))

    @respx.mock
    def test_data_endpoint_network_error_raises_adapter_error(self, http_client):
        respx.get(self.BOARD_URL).mock(
            return_value=httpx.Response(200, text=rippling_next_data_html("BUILD123"))
        )
        respx.get(self.DATA_URL).mock(side_effect=httpx.ConnectTimeout("timed out"))
        adapter = RipplingAdapter(http_client)
        with pytest.raises(AdapterError):
            list(adapter.fetch_postings("acme"))


def workable_detail(shortcode: str, title: str, **overrides) -> dict:
    detail = {
        "shortcode": shortcode,
        "title": title,
        "remote": True,
        "workplace": "remote",
        "type": "full",
        "location": {
            "city": "Columbus",
            "region": "Ohio",
            "country": "United States",
            "hidden": False,
        },
        "locations": [
            {"city": "Columbus", "region": "Ohio", "country": "United States", "hidden": False}
        ],
        "published": "2026-10-01T00:00:00.000Z",
        "department": ["Engineering"],
        "description": "<p>Build our maintenance platform in C#.</p>",
        "requirements": "<p>5+ years .NET.</p>",
        "benefits": "<p>100% paid health.</p>",
        "salary_from": 150000,
        "salary_to": 185000,
        "salary_currency_iso_code": "USD",
        "salary_frequency": "year",
    }
    return {**detail, **overrides}


class TestWorkableAdapter:
    LIST_URL = "https://apply.workable.com/api/v3/accounts/fmx/jobs"

    @staticmethod
    def detail_url(shortcode: str) -> str:
        return f"https://apply.workable.com/api/v2/accounts/fmx/jobs/{shortcode}"

    @respx.mock
    def test_pages_by_token_and_fetches_detail_only_for_engineering_titles(self, http_client):
        bodies = []

        def list_page(request):
            body = json.loads(request.content)
            bodies.append(body)
            if "token" not in body:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"shortcode": "AAA", "title": "Senior Software Developer"},
                            {"shortcode": "BBB", "title": "Account Executive"},
                        ],
                        "nextPage": "tok-2",
                        "total": 3,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "results": [{"shortcode": "CCC", "title": "Software Developer 2"}],
                    "total": 3,
                },
            )

        respx.post(self.LIST_URL).mock(side_effect=list_page)
        aaa = respx.get(self.detail_url("AAA")).mock(
            return_value=httpx.Response(
                200, json=workable_detail("AAA", "Senior Software Developer")
            )
        )
        bbb = respx.get(self.detail_url("BBB")).mock(
            return_value=httpx.Response(200, json=workable_detail("BBB", "Account Executive"))
        )
        respx.get(self.detail_url("CCC")).mock(
            return_value=httpx.Response(200, json=workable_detail("CCC", "Software Developer 2"))
        )

        postings = sorted(
            WorkableAdapter(http_client).fetch_postings("fmx"), key=lambda p: p.source_job_id
        )

        assert [b.get("token") for b in bodies] == [None, "tok-2"]
        assert (aaa.call_count, bbb.call_count) == (1, 0)
        assert [p.source_job_id for p in postings] == ["AAA", "CCC"]
        posting = postings[0]
        assert posting.title == "Senior Software Developer"
        assert posting.location_raw == "Remote - Columbus, Ohio, United States"
        assert posting.workplace_type == WorkplaceType.REMOTE
        assert posting.employment_type_raw == "Full-time"
        assert posting.department == "Engineering"
        assert "Build our maintenance platform" in posting.description_html
        assert "5+ years .NET" in posting.description_html
        assert posting.posting_url == "https://apply.workable.com/fmx/j/AAA/"
        assert posting.apply_url == "https://apply.workable.com/fmx/j/AAA/apply/"
        assert (
            posting.salary_min,
            posting.salary_max,
            posting.salary_currency,
            posting.salary_period,
        ) == (150000, 185000, "USD", "year")
        assert posting.salary_source == SalarySource.STRUCTURED

    @respx.mock
    def test_normalizes_to_a_remote_us_full_time_posting(
        self, http_client, settings, sample_company
    ):
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"shortcode": "AAA", "title": "Senior Software Developer"}]}
            )
        )
        respx.get(self.detail_url("AAA")).mock(
            return_value=httpx.Response(
                200,
                json=workable_detail(
                    "AAA",
                    "Senior Software Developer",
                    locations=[{"country": "United States", "hidden": False}],
                    location=None,
                ),
            )
        )

        (raw,) = WorkableAdapter(http_client).fetch_postings("fmx")
        sample_company.id = 1
        job = normalize_posting(raw, sample_company, settings)

        assert raw.location_raw == "Remote - United States"
        assert job.remote_scope == RemoteScope.REMOTE_US
        assert job.employment_type == EmploymentType.FULL_TIME
        assert job.salary_max == 185000

    @respx.mock
    def test_monthly_salary_is_annualized_and_hourly_kept_hourly(self, http_client):
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {"shortcode": "MON", "title": "Backend Developer"},
                        {"shortcode": "HR", "title": "Backend Developer"},
                    ]
                },
            )
        )
        respx.get(self.detail_url("MON")).mock(
            return_value=httpx.Response(
                200,
                json=workable_detail(
                    "MON",
                    "Backend Developer",
                    salary_from=12000,
                    salary_to=15000,
                    salary_frequency="month",
                ),
            )
        )
        respx.get(self.detail_url("HR")).mock(
            return_value=httpx.Response(
                200,
                json=workable_detail(
                    "HR", "Backend Developer", salary_from=80, salary_to=95, salary_frequency="hour"
                ),
            )
        )

        by_id = {p.source_job_id: p for p in WorkableAdapter(http_client).fetch_postings("fmx")}

        assert (by_id["MON"].salary_min, by_id["MON"].salary_max, by_id["MON"].salary_period) == (
            144000,
            180000,
            "year",
        )
        assert (by_id["HR"].salary_min, by_id["HR"].salary_max, by_id["HR"].salary_period) == (
            80,
            95,
            "hour",
        )

    @respx.mock
    def test_no_published_salary_and_onsite_contract_role(self, http_client):
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"shortcode": "AAA", "title": "Software Engineer"}]}
            )
        )
        respx.get(self.detail_url("AAA")).mock(
            return_value=httpx.Response(
                200,
                json=workable_detail(
                    "AAA",
                    "Software Engineer",
                    remote=False,
                    workplace="on_site",
                    type="contract",
                    salary_from=None,
                    salary_to=None,
                    salary_frequency=None,
                ),
            )
        )

        (posting,) = WorkableAdapter(http_client).fetch_postings("fmx")

        assert posting.location_raw == "Columbus, Ohio, United States"
        assert posting.workplace_type == WorkplaceType.ONSITE
        assert posting.employment_type_raw == "Contract"
        assert posting.salary_source == SalarySource.NONE
        assert posting.salary_currency is None

    @respx.mock
    def test_a_failed_detail_fetch_skips_only_that_job(self, http_client):
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "results": [
                        {"shortcode": "AAA", "title": "Software Developer"},
                        {"shortcode": "BBB", "title": "Software Developer"},
                    ]
                },
            )
        )
        respx.get(self.detail_url("AAA")).mock(return_value=httpx.Response(500))
        respx.get(self.detail_url("BBB")).mock(
            return_value=httpx.Response(200, json=workable_detail("BBB", "Software Developer"))
        )

        assert [p.source_job_id for p in WorkableAdapter(http_client).fetch_postings("fmx")] == [
            "BBB"
        ]

    @respx.mock
    def test_a_transient_detail_failure_is_retried(self, http_client):
        # Observed live: Siemens' Avature board timed out on ~5% of parallel detail requests.
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"shortcode": "AAA", "title": "Software Developer"}]}
            )
        )
        route = respx.get(self.detail_url("AAA")).mock(
            side_effect=[
                httpx.ReadTimeout("timed out"),
                httpx.Response(200, json=workable_detail("AAA", "Software Developer")),
            ]
        )

        adapter = WorkableAdapter(http_client)
        postings = list(adapter.fetch_postings("fmx"))

        assert route.call_count == 2
        assert [p.source_job_id for p in postings] == ["AAA"]
        assert adapter.incomplete is False

    @respx.mock
    def test_a_detail_that_keeps_failing_marks_the_fetch_incomplete(self, http_client):
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(
                200, json={"results": [{"shortcode": "AAA", "title": "Software Developer"}]}
            )
        )
        route = respx.get(self.detail_url("AAA")).mock(return_value=httpx.Response(503))

        adapter = WorkableAdapter(http_client)

        assert list(adapter.fetch_postings("fmx")) == []
        assert route.call_count == 3  # the first try and two retries
        assert adapter.incomplete is True

    @respx.mock
    def test_a_rate_limited_list_page_is_retried(self, http_client):
        # Observed live: FMX's board answered 429 on four crawls and failed the whole board.
        route = respx.post(self.LIST_URL).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "1"}),
                httpx.Response(
                    200, json={"results": [{"shortcode": "AAA", "title": "Software Developer"}]}
                ),
            ]
        )
        respx.get(self.detail_url("AAA")).mock(
            return_value=httpx.Response(200, json=workable_detail("AAA", "Software Developer"))
        )

        assert [p.source_job_id for p in WorkableAdapter(http_client).fetch_postings("fmx")] == [
            "AAA"
        ]
        assert route.call_count == 2

    @respx.mock
    def test_unknown_account_is_an_adapter_error(self, http_client):
        respx.post(self.LIST_URL).mock(return_value=httpx.Response(404))

        with pytest.raises(AdapterError, match="workable board 'fmx'"):
            WorkableAdapter(http_client).fetch_postings("fmx")

    @respx.mock
    def test_unexpected_list_shape_is_an_adapter_error(self, http_client):
        respx.post(self.LIST_URL).mock(
            return_value=httpx.Response(200, json={"results": [{"title": "no shortcode"}]})
        )

        with pytest.raises(AdapterError, match="unexpected response shape"):
            WorkableAdapter(http_client).fetch_postings("fmx")


def jibe_job(req_id: str, title: str, **overrides) -> dict:
    data = {
        "req_id": req_id,
        "title": title,
        "description": "<p>Build GitHub.</p>",
        "responsibilities": "<p>Ship features.</p>",
        "qualifications": "<p>5+ years backend.</p>",
        "location_name": "US Remote",
        "full_location": "United States",
        "employment_type": "FULL_TIME",
        "posted_date": "2026-10-09T16:45:00+0000",
        "apply_url": f"https://careers-githubinc.icims.com/jobs/{req_id}/login",
        "salary_min_value": "0",
        "salary_max_value": "0",
    }
    return {"data": {**data, **overrides}}


class TestJibeAdapter:
    URL = "https://www.github.careers/api/jobs"

    @respx.mock
    def test_pages_until_total_count_and_reads_full_records(self, http_client):
        route = respx.get(self.URL).mock(
            side_effect=[
                httpx.Response(
                    200, json={"jobs": [jibe_job("1", "Senior Software Engineer")], "totalCount": 2}
                ),
                httpx.Response(
                    200, json={"jobs": [jibe_job("2", "Account Executive")], "totalCount": 2}
                ),
            ]
        )

        postings = list(JibeAdapter(http_client).fetch_postings("www.github.careers"))

        assert route.call_count == 2
        assert [p.source_job_id for p in postings] == ["1", "2"]
        posting = postings[0]
        assert posting.location_raw == "US Remote (United States)"
        assert posting.employment_type_raw == "Full-time"
        assert (
            "Build GitHub" in posting.description_html
            and "5+ years backend" in posting.description_html
        )
        assert posting.posting_url == "https://www.github.careers/jobs/1?lang=en-us"
        assert posting.apply_url == "https://careers-githubinc.icims.com/jobs/1/login"
        assert posting.published_at == "2026-10-09T16:45:00+00:00"
        assert posting.salary_source == SalarySource.NONE  # "0" placeholders are not a salary

    @respx.mock
    def test_board_filters_are_forwarded_and_long_dates_parsed(self, http_client):
        route = respx.get(self.URL.replace("www.github.careers", "careers.se.com")).mock(
            return_value=httpx.Response(
                200,
                json={
                    "jobs": [
                        jibe_job(
                            "7",
                            "Software Engineer",
                            posted_date="October 12, 2026",
                            salary_min_value="150000",
                            salary_max_value="190000",
                            employment_type="CONTRACTOR",
                        )
                    ],
                    "totalCount": 1,
                },
            )
        )

        (posting,) = JibeAdapter(http_client).fetch_postings("careers.se.com?country=United States")

        assert route.calls[0].request.url.params["country"] == "United States"
        assert posting.published_at == "2026-10-12T00:00:00"
        assert (posting.salary_min, posting.salary_max, posting.salary_period) == (
            150000,
            190000,
            "year",
        )
        assert posting.employment_type_raw == "Contract"

    @respx.mock
    def test_remote_us_posting_normalizes_to_remote_us(self, http_client, settings, sample_company):
        respx.get(self.URL).mock(
            return_value=httpx.Response(
                200, json={"jobs": [jibe_job("1", "Senior Software Engineer")], "totalCount": 1}
            )
        )
        (raw,) = JibeAdapter(http_client).fetch_postings("www.github.careers")
        sample_company.id = 1

        assert (
            normalize_posting(raw, sample_company, settings).remote_scope == RemoteScope.REMOTE_US
        )

    @respx.mock
    def test_unexpected_shape_is_an_adapter_error(self, http_client):
        respx.get(self.URL).mock(
            return_value=httpx.Response(200, json={"jobs": [{"data": {"title": "no id"}}]})
        )

        with pytest.raises(AdapterError, match="unexpected response shape"):
            JibeAdapter(http_client).fetch_postings("www.github.careers")


class TestOracleAdapter:
    HOST = "fa-test.fa.ocs.oraclecloud.com"
    LIST = f"https://{HOST}/hcmRestApi/resources/latest/recruitingCEJobRequisitions"
    DETAIL = f"https://{HOST}/hcmRestApi/resources/latest/recruitingCEJobRequisitionDetails"

    @staticmethod
    def detail(req_id: str, title: str, **overrides) -> dict:
        item = {
            "Id": req_id,
            "Title": title,
            "ExternalDescriptionStr": "<p>Edge platform.</p>",
            "ExternalQualificationsStr": "<p>Python.</p>",
            "PrimaryLocation": "United States",
            "WorkplaceType": "Remote",
            "JobSchedule": "Full time",
            "ExternalPostedStartDate": "2026-10-13T02:13:26+00:00",
        }
        return {"items": [{**item, **overrides}]}

    @respx.mock
    def test_pages_by_offset_and_fetches_detail_only_for_engineering_titles(self, http_client):
        finders = []

        def page(request):
            finders.append(request.url.params["finder"])
            if "offset=0" in request.url.params["finder"]:
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "TotalJobsCount": 3,
                                "requisitionList": [
                                    {"Id": "1", "Title": "Senior Software Engineer"},
                                    {"Id": "2", "Title": "Field Marketing Intern"},
                                ],
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "TotalJobsCount": 3,
                            "requisitionList": [{"Id": "3", "Title": "Software Engineer II"}],
                        }
                    ]
                },
            )

        respx.get(self.LIST).mock(side_effect=page)
        details = {
            "1": self.detail("1", "Senior Software Engineer"),
            "3": self.detail("3", "Software Engineer II", WorkplaceType="Hybrid"),
        }
        detail_route = respx.get(self.DETAIL).mock(
            side_effect=lambda request: httpx.Response(
                200, json=details[request.url.params["finder"].split('"')[1]]
            )
        )

        adapter = OracleAdapter(http_client)
        postings = sorted(
            adapter.fetch_postings(f"{self.HOST}/CX_1"), key=lambda p: p.source_job_id
        )

        assert [f.split(",")[2] for f in finders] == ["offset=0", "offset=100"]
        assert detail_route.call_count == 2
        assert [p.source_job_id for p in postings] == ["1", "3"]
        assert postings[0].workplace_type == WorkplaceType.REMOTE
        assert postings[1].workplace_type == WorkplaceType.HYBRID
        assert postings[0].location_raw == "United States"
        assert (
            "Edge platform" in postings[0].description_html
            and "Python" in postings[0].description_html
        )
        assert (
            postings[0].posting_url
            == f"https://{self.HOST}/hcmUI/CandidateExperience/en/sites/CX_1/job/1"
        )
        assert adapter.incomplete is False

    @respx.mock
    def test_board_id_needs_a_site_number(self, http_client):
        with pytest.raises(AdapterError, match="expected"):
            OracleAdapter(http_client).fetch_postings(self.HOST)

    @respx.mock
    def test_a_detail_that_keeps_failing_marks_the_fetch_incomplete(self, http_client):
        respx.get(self.LIST).mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "TotalJobsCount": 1,
                            "requisitionList": [{"Id": "1", "Title": "Software Engineer"}],
                        }
                    ]
                },
            )
        )
        respx.get(self.DETAIL).mock(return_value=httpx.Response(502))

        adapter = OracleAdapter(http_client)

        assert list(adapter.fetch_postings(f"{self.HOST}/CX_1")) == []
        assert adapter.incomplete is True


class TestDirectEmployersAdapter:
    URL = "https://prod-search-api.jobsyn.org/api/v1/solr/search"

    @respx.mock
    def test_sends_the_site_as_x_origin_and_pages_until_done(self, http_client):
        job = {
            "guid": "ABC",
            "title_exact": "Principal Data Engineer - Databricks",
            "description": "<p>Pay $138,500 - $207,750.</p>",
            "location_exact": "Seatac, WA",
            "job_type": "Full-Time",
            "date_new": "2026-02-24T01:00:35Z",
        }
        route = respx.get(self.URL).mock(
            side_effect=[
                httpx.Response(200, json={"jobs": [job], "pagination": {"has_more_pages": True}}),
                httpx.Response(
                    200,
                    json={
                        "jobs": [{**job, "guid": "DEF", "title_exact": "Cargo Agent"}],
                        "pagination": {"has_more_pages": False},
                    },
                ),
            ]
        )

        postings = list(DirectEmployersAdapter(http_client).fetch_postings("careers.alaskaair.com"))

        assert {call.request.headers["x-origin"] for call in route.calls} == {
            "careers.alaskaair.com"
        }
        assert [call.request.url.params["page"] for call in route.calls] == ["1", "2"]
        assert [p.source_job_id for p in postings] == ["ABC", "DEF"]
        assert postings[0].posting_url == "https://careers.alaskaair.com/ABC/job/"
        assert postings[0].location_raw == "Seatac, WA"
        assert "$138,500" in postings[0].description_html


class TestPinpointAdapter:
    URL = "https://infor.pinpointhq.com/postings.json"

    @staticmethod
    def posting(**overrides) -> dict:
        posting = {
            "id": "1",
            "title": "Senior Software Engineer",
            "url": "https://careers.infor.com/en/postings/abc",
            "description": "<p>Build ERP.</p>",
            "key_responsibilities": "<p>Own services.</p>",
            "skills_knowledge_expertise": "<p>C#.</p>",
            "benefits": None,
            "location": {"city": "Atlanta", "name": "Atlanta", "province": "Georgia"},
            "workplace_type": "hybrid",
            "employment_type_text": "Full Time",
            "compensation_visible": False,
            "compensation_minimum": None,
            "compensation_maximum": None,
            "compensation_frequency": None,
            "job": {"department": {"name": "Engineering"}},
        }
        return {**posting, **overrides}

    @respx.mock
    def test_reads_the_whole_feed(self, http_client):
        respx.get(self.URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        self.posting(),
                        self.posting(
                            id="2",
                            workplace_type="remote",
                            location={"name": "Remote", "city": None, "province": "Remote"},
                            compensation_visible=True,
                            compensation_minimum=12000,
                            compensation_maximum=15000,
                            compensation_currency="USD",
                            compensation_frequency="month",
                        ),
                    ]
                },
            )
        )

        hybrid, remote = PinpointAdapter(http_client).fetch_postings("infor")

        assert hybrid.location_raw == "Atlanta, Georgia"
        assert hybrid.workplace_type == WorkplaceType.HYBRID
        assert hybrid.employment_type_raw == "Full Time"
        assert hybrid.department == "Engineering"
        assert "Build ERP" in hybrid.description_html and "C#" in hybrid.description_html
        assert hybrid.salary_source == SalarySource.NONE
        assert remote.location_raw == "Remote"
        assert remote.workplace_type == WorkplaceType.REMOTE
        assert (remote.salary_min, remote.salary_max, remote.salary_period) == (
            144000,
            180000,
            "year",
        )

    @respx.mock
    def test_hidden_compensation_is_not_a_salary(self, http_client):
        respx.get(self.URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        self.posting(
                            compensation_visible=False,
                            compensation_minimum=100000,
                            compensation_maximum=120000,
                        )
                    ]
                },
            )
        )

        (posting,) = PinpointAdapter(http_client).fetch_postings("infor")

        assert posting.salary_source == SalarySource.NONE
        assert posting.salary_min is None

    @respx.mock
    def test_unknown_company_is_an_adapter_error(self, http_client):
        respx.get(self.URL).mock(return_value=httpx.Response(404))

        with pytest.raises(AdapterError, match="pinpoint board 'infor'"):
            PinpointAdapter(http_client).fetch_postings("infor")


class TestGemAdapter:
    URL = "https://api.gem.com/job_board/v0/acme/job_posts/"

    @staticmethod
    def post(**overrides) -> dict:
        post = {
            "id": "am9icG9zdDox",
            "title": " Senior Backend Engineer — Platform ",
            "absolute_url": "https://jobs.gem.com/acme/am9icG9zdDox",
            "content": "<h3>Description</h3><p>Build APIs. $180,000 - $220,000.</p>",
            "content_plain": "Description\nBuild APIs.",
            "location": {"name": "United States - Remote"},
            "location_type": "remote",
            "offices": [
                {"name": "Wilmington, NC ", "location": {"name": "United States - Remote"}}
            ],
            "departments": [{"id": "d1", "name": "Engineering"}],
            "employment_type": "full_time",
            "first_published_at": "2026-10-20T18:45:25.469Z",
            "updated_at": "2026-11-20T15:02:53.568Z",
        }
        return {**post, **overrides}

    @respx.mock
    def test_reads_every_post(self, http_client):
        respx.get(self.URL).mock(
            return_value=httpx.Response(
                200,
                json=[
                    self.post(),
                    self.post(
                        id="am9icG9zdDoy",
                        location={"name": ""},
                        location_type="in_office",
                        offices=[
                            {"name": "Seattle Hybrid", "location": None},
                            {"name": "SF", "location": {"name": "San Francisco, United States"}},
                        ],
                    ),
                ],
            )
        )

        remote, office = GemAdapter(http_client).fetch_postings("acme")

        assert remote.title == "Senior Backend Engineer — Platform"
        assert remote.location_raw == "United States - Remote"
        assert remote.workplace_type == WorkplaceType.REMOTE
        assert normalize_employment_type(remote.employment_type_raw) == EmploymentType.FULL_TIME
        assert remote.department == "Engineering"
        assert remote.published_at == "2026-10-20T18:45:25.469Z"
        assert "$180,000 - $220,000" in remote.description_html
        assert remote.posting_url == "https://jobs.gem.com/acme/am9icG9zdDox"
        # An empty location falls back to the offices, by place where one is given.
        assert office.location_raw == "Seattle Hybrid; San Francisco, United States"
        assert office.workplace_type == WorkplaceType.ONSITE

    @respx.mock
    def test_unknown_board_is_an_adapter_error(self, http_client):
        respx.get(self.URL).mock(return_value=httpx.Response(404))

        with pytest.raises(AdapterError, match="gem board 'acme'"):
            GemAdapter(http_client).fetch_postings("acme")

    @respx.mock
    def test_an_unexpected_shape_is_an_adapter_error(self, http_client):
        respx.get(self.URL).mock(return_value=httpx.Response(200, json={"error": "no board"}))

        with pytest.raises(AdapterError, match="unexpected response shape"):
            GemAdapter(http_client).fetch_postings("acme")


class TestBambooHRAdapter:
    LIST_URL = "https://acme.bamboohr.com/careers/list"

    @staticmethod
    def detail_url(job_id: str) -> str:
        return f"https://acme.bamboohr.com/careers/{job_id}/detail"

    @staticmethod
    def detail(job_id: str, title: str, **overrides) -> dict:
        opening = {
            "jobOpeningShareUrl": f"https://acme.bamboohr.com/careers/{job_id}",
            "jobOpeningName": title,
            "description": "<p>Build the platform in Python.</p>",
            "compensation": None,
            "datePosted": "2026-06-26",
            "departmentLabel": "Development",
            "employmentStatusLabel": "Full-Time",
            "location": {"city": None, "state": None, "postalCode": None, "addressCountry": None},
            "atsLocation": {"country": None, "state": None, "city": None},
            "locationType": "2",
        }
        return {"meta": {}, "result": {"jobOpening": {**opening, **overrides}, "formFields": {}}}

    @staticmethod
    def listing(*briefs: tuple[str, str]) -> dict:
        return {
            "meta": {"totalCount": len(briefs)},
            "result": [{"id": job_id, "jobOpeningName": title} for job_id, title in briefs],
        }

    @respx.mock
    def test_reads_engineering_postings_only(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(
                200,
                json=self.listing(
                    ("384", "Senior Full-Stack Developer"),
                    ("395", "Account Executive"),
                    ("385", "Senior Software Engineer"),
                ),
            )
        )
        respx.get(self.detail_url("384")).mock(
            return_value=httpx.Response(
                200,
                json=self.detail(
                    "384",
                    "Senior Full-Stack Developer",
                    compensation="$150,000 - $180,000",
                    atsLocation={"country": "United States", "state": "Florida", "city": None},
                    locationType="1",
                ),
            )
        )
        respx.get(self.detail_url("385")).mock(
            return_value=httpx.Response(
                200,
                json=self.detail(
                    "385",
                    "Senior Software Engineer",
                    location={"city": "Scottsdale", "state": "Arizona", "addressCountry": None},
                ),
            )
        )
        sales = respx.get(self.detail_url("395"))

        remote, office = BambooHRAdapter(http_client).fetch_postings("acme")

        assert not sales.called  # the title gate runs before any detail request
        assert remote.source_job_id == "384"
        assert remote.location_raw == "Florida, United States"
        assert remote.workplace_type == WorkplaceType.REMOTE
        assert "Compensation: $150,000 - $180,000" in remote.description_html
        assert remote.posting_url == "https://acme.bamboohr.com/careers/384"
        assert remote.employment_type_raw == "Full-Time"
        assert remote.published_at == "2026-06-26"
        # Only "1" is read as remote; anything else is left to the location and the text.
        assert office.location_raw == "Scottsdale, Arizona"
        assert office.workplace_type is None

    @respx.mock
    def test_a_detail_that_keeps_failing_marks_the_fetch_incomplete(self, http_client):
        respx.get(self.LIST_URL).mock(
            return_value=httpx.Response(200, json=self.listing(("384", "Software Engineer")))
        )
        respx.get(self.detail_url("384")).mock(return_value=httpx.Response(503))

        adapter = BambooHRAdapter(http_client)

        assert list(adapter.fetch_postings("acme")) == []
        assert adapter.incomplete is True

    @respx.mock
    def test_unknown_company_is_an_adapter_error(self, http_client):
        respx.get(self.LIST_URL).mock(return_value=httpx.Response(404))

        with pytest.raises(AdapterError, match="bamboohr board 'acme'"):
            BambooHRAdapter(http_client).fetch_postings("acme")
