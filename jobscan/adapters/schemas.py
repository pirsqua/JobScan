"""Pydantic models for the raw JSON each ATS API returns.

These validate the external data at the boundary — before anything in this codebase reads a
field off it — so an unexpected shape (a renamed field, a missing list) surfaces as a clear
AdapterError instead of a KeyError/TypeError deep in normalization. ``extra="ignore"`` because
these are third-party APIs that add fields over time; we only assert the shape of what we read.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter

# ---------------------------------------------------------------------------
# Greenhouse: GET https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true
# ---------------------------------------------------------------------------


class GreenhouseLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None


class GreenhouseDepartment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None


class GreenhouseMetadataField(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    # Greenhouse custom-field values vary by field type (text, number, multi-select list, ...).
    # We only ever read fields whose *name* matches a salary/employment-type pattern and stringify
    # the value, so there's no real shape to validate here — Any is the honest type.
    value: Any = None


class GreenhouseJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: int
    title: str = ""
    location: GreenhouseLocation | None = None
    absolute_url: str | None = None
    content: str | None = None
    # Greenhouse sends an explicit JSON null (not just an omitted key) for these on some boards
    # when there's nothing to report — Optional, defaulting to None, handles both cases.
    metadata: list[GreenhouseMetadataField] | None = None
    departments: list[GreenhouseDepartment] | None = None
    updated_at: str | None = None
    first_published: str | None = None


class GreenhouseJobsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobs: list[GreenhouseJob]


# ---------------------------------------------------------------------------
# Ashby: GET https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true
# ---------------------------------------------------------------------------


class AshbyCompensation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    compensationTierSummary: str | None = None
    scrapeableCompensationSalarySummary: str | None = None


class AshbyJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    title: str = ""
    location: str | None = None
    # Observed live (Plaid): isRemote is True on 111 of 119 postings, including every Hybrid one —
    # it means "some remote allowed", not "remote role". workplaceType ("Remote"/"Hybrid"/"OnSite")
    # is the field that actually says which.
    isRemote: bool | None = None
    workplaceType: str | None = None
    employmentType: str | None = None
    descriptionHtml: str | None = None
    descriptionPlain: str | None = None
    jobUrl: str | None = None
    applyUrl: str | None = None
    department: str | None = None
    team: str | None = None
    publishedAt: str | None = None
    compensation: AshbyCompensation | None = None


class AshbyJobBoardResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobs: list[AshbyJob]


# ---------------------------------------------------------------------------
# Lever: GET https://api.lever.co/v0/postings/{company}?mode=json  (top-level JSON array)
# ---------------------------------------------------------------------------


class LeverCategories(BaseModel):
    model_config = ConfigDict(extra="ignore")
    location: str | None = None
    commitment: str | None = None
    team: str | None = None
    department: str | None = None


class LeverSalaryRange(BaseModel):
    model_config = ConfigDict(extra="ignore")
    min: float | None = None
    max: float | None = None
    currency: str | None = None
    interval: str | None = None


class LeverListSection(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str | None = None
    content: str | None = None


class LeverPosting(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    text: str = ""
    categories: LeverCategories | None = None
    workplaceType: str | None = None
    description: str | None = None
    descriptionPlain: str | None = None
    lists: list[LeverListSection] | None = None
    additional: str | None = None
    hostedUrl: str | None = None
    applyUrl: str | None = None
    salaryRange: LeverSalaryRange | None = None
    createdAt: float | None = None


LeverPostingsAdapter = TypeAdapter(list[LeverPosting])


# ---------------------------------------------------------------------------
# Workday: POST https://{tenant}.{cluster}.myworkdayjobs.com/wday/cxs/{tenant}/{site}/jobs
#          GET  https://{tenant}.{cluster}.myworkdayjobs.com/wday/cxs/{tenant}/{site}{externalPath}
# ---------------------------------------------------------------------------


class WorkdayJobBrief(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = ""
    externalPath: str | None = None
    locationsText: str | None = None


class WorkdayJobsListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    total: int = 0
    jobPostings: list[WorkdayJobBrief] = []


class WorkdayJobPostingInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = ""
    jobDescription: str | None = None
    location: str | None = None
    timeType: str | None = None
    jobReqId: str | None = None
    externalUrl: str | None = None


class WorkdayJobDetailResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobPostingInfo: WorkdayJobPostingInfo


# ---------------------------------------------------------------------------
# Jobvite: GET https://jobs.jobvite.com/{company} (HTML list)
#          GET https://jobs.jobvite.com/{company}/job/{id} (HTML detail, with an embedded
#          schema.org JobPosting JSON-LD block carrying the full description/salary/type)
# ---------------------------------------------------------------------------


class JsonLdQuantitativeValue(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # minValue/maxValue come back as an empty string, not an absent field, when a company hasn't
    # published a range — str | float so both the empty-string and populated cases validate.
    minValue: str | float | None = None
    maxValue: str | float | None = None
    unitText: str | None = None


class JsonLdBaseSalary(BaseModel):
    model_config = ConfigDict(extra="ignore")
    currency: str | None = None
    value: JsonLdQuantitativeValue | None = None


# ---------------------------------------------------------------------------
# Esri: POST https://esearchapi.esri.com/search
# ---------------------------------------------------------------------------


class EsriSearchHitDoc(BaseModel):
    model_config = ConfigDict(extra="ignore")
    displayurl: str | None = None
    # Includes a " Job | Esri Career Opportunity" SEO suffix; metaFields.JobTitle is the clean
    # title and is preferred where present.
    title: str = ""
    metaFields: dict[str, Any] = {}


class EsriSearchHit(BaseModel):
    model_config = ConfigDict(extra="ignore")
    doc: EsriSearchHitDoc


class EsriSearchInner(BaseModel):
    model_config = ConfigDict(extra="ignore")
    count: int = 0
    hits: list[EsriSearchHit] = []


class EsriSearchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    search: EsriSearchInner


class JobPostingJsonLd(BaseModel):
    """schema.org JobPosting structured data embedded on detail pages for SEO/Google-for-Jobs
    indexing — a de facto standard read by the Jobvite, JazzHR and iCIMS adapters (via
    jobscan.adapters.jsonld)."""

    model_config = ConfigDict(extra="ignore")
    title: str = ""
    description: str | None = None
    datePosted: str | None = None
    employmentType: str | None = None
    baseSalary: JsonLdBaseSalary | None = None
    jobLocationType: str | None = None  # schema.org: "TELECOMMUTE" marks a remote role


# ---------------------------------------------------------------------------
# SmartRecruiters: GET https://api.smartrecruiters.com/v1/companies/{company}/postings
#                  GET https://api.smartrecruiters.com/v1/companies/{company}/postings/{id}
# ---------------------------------------------------------------------------


class SmartRecruitersLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    fullLocation: str | None = None
    remote: bool | None = None
    hybrid: bool | None = None


class SmartRecruitersLabeled(BaseModel):
    """department/function/typeOfEmployment/experienceLevel all share this {id, label} shape —
    only label is ever read."""

    model_config = ConfigDict(extra="ignore")
    label: str | None = None


class SmartRecruitersPostingBrief(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str = ""


class SmartRecruitersPostingsListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    totalFound: int = 0
    content: list[SmartRecruitersPostingBrief] = []


class SmartRecruitersCompensation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    min: float | None = None
    max: float | None = None
    currency: str | None = None
    period: str | None = None  # observed live: "YEARLY" or "HOURLY"


class SmartRecruitersJobAdSection(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str | None = None
    text: str | None = None


class SmartRecruitersJobAdSections(BaseModel):
    model_config = ConfigDict(extra="ignore")
    companyDescription: SmartRecruitersJobAdSection | None = None
    jobDescription: SmartRecruitersJobAdSection | None = None
    qualifications: SmartRecruitersJobAdSection | None = None
    additionalInformation: SmartRecruitersJobAdSection | None = None


class SmartRecruitersJobAd(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sections: SmartRecruitersJobAdSections | None = None


class SmartRecruitersPostingDetail(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str = ""
    location: SmartRecruitersLocation | None = None
    department: SmartRecruitersLabeled | None = None
    function: SmartRecruitersLabeled | None = None
    typeOfEmployment: SmartRecruitersLabeled | None = None
    releasedDate: str | None = None
    postingUrl: str | None = None
    applyUrl: str | None = None
    jobAd: SmartRecruitersJobAd | None = None
    compensation: SmartRecruitersCompensation | None = None


# ---------------------------------------------------------------------------
# Rippling ATS: GET https://ats.rippling.com/{slug}/jobs (HTML; embeds a __NEXT_DATA__ script
#               tag carrying the current Next.js buildId)
#         GET https://ats.rippling.com/_next/data/{buildId}/en-GB/{slug}/jobs.json
#             ?jobBoardSlug={slug}&page={n}
#         GET https://ats.rippling.com/_next/data/{buildId}/en-GB/{slug}/jobs/{id}.json
#             ?jobBoardSlug={slug}&jobId={id}
# ---------------------------------------------------------------------------


class RipplingBriefLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    workplaceType: str | None = None  # observed live: "REMOTE" / "HYBRID" / "ON_SITE"


class RipplingJobBrief(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str = ""
    locations: list[RipplingBriefLocation] = []


class RipplingJobPostsPage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    items: list[RipplingJobBrief] = []
    page: int = 0
    totalPages: int = 1


class RipplingDepartment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None


class RipplingEmploymentType(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # Observed live: `id` carries the human-readable string ("Salaried, full-time") and `label`
    # the internal code ("SALARIED_FT") — the reverse of what the names suggest.
    id: str | None = None
    label: str | None = None


class RipplingPayRange(BaseModel):
    """One location's pay band. Observed live (InRule): a Chicago band and a "Remote (United
    States)" band, frequency "YEAR", that appear nowhere in the description text."""

    model_config = ConfigDict(extra="ignore")
    location: str | None = None
    currency: str | None = None
    frequency: str | None = None
    rangeStart: float | None = None
    rangeEnd: float | None = None
    isRemote: bool = False


class RipplingJobPost(BaseModel):
    model_config = ConfigDict(extra="ignore")
    uuid: str | None = None
    name: str = ""
    # Keyed by section name (e.g. "company", "role") with HTML values; section names observed to
    # vary by company, so this is read as a plain dict and all values are concatenated rather
    # than assuming specific keys exist.
    description: dict[str, str] = {}
    workLocations: list[str] = []
    department: RipplingDepartment | None = None
    employmentType: RipplingEmploymentType | None = None
    createdOn: str | None = None
    url: str | None = None
    payRangeDetails: list[RipplingPayRange] = []


# ---------------------------------------------------------------------------
# Workable hosted job board (apply.workable.com/{account}):
#   POST https://apply.workable.com/api/v3/accounts/{account}/jobs   (list, token-paged)
#   GET  https://apply.workable.com/api/v2/accounts/{account}/jobs/{shortcode}   (detail)
# ---------------------------------------------------------------------------


class WorkableLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    city: str | None = None
    region: str | None = None
    country: str | None = None
    hidden: bool = False


class WorkableJobSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")
    shortcode: str
    title: str = ""


class WorkableJobsPage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    results: list[WorkableJobSummary] = []
    nextPage: str | None = None


class WorkableJobDetail(BaseModel):
    model_config = ConfigDict(extra="ignore")
    shortcode: str
    title: str = ""
    remote: bool | None = None
    # "remote", "hybrid" or "on_site".
    workplace: str | None = None
    location: WorkableLocation | None = None
    locations: list[WorkableLocation] = []
    published: str | None = None
    # "full", "part", "contract", "temporary", "internship", ...
    type: str | None = None
    department: list[str] = []
    description: str | None = None
    requirements: str | None = None
    benefits: str | None = None
    salary_from: float | None = None
    salary_to: float | None = None
    salary_currency_iso_code: str | None = None
    # "year", "month", "hour", ...
    salary_frequency: str | None = None


# ---------------------------------------------------------------------------
# iCIMS career sites (formerly Jibe): GET https://{host}/api/jobs?page={n}&limit=100
# ---------------------------------------------------------------------------


class JibeJobData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    req_id: str
    title: str = ""
    description: str | None = None
    responsibilities: str | None = None
    qualifications: str | None = None
    location_name: str | None = None
    full_location: str | None = None
    employment_type: str | None = None
    posted_date: str | None = None
    apply_url: str | None = None
    department: str | None = None
    # Strings on the wire ("0", "None", "150000"); read through _salary in the adapter.
    salary_min_value: str | float | None = None
    salary_max_value: str | float | None = None


class JibeJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    data: JibeJobData


class JibeJobsPage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobs: list[JibeJob] = []
    totalCount: int = 0


# ---------------------------------------------------------------------------
# Oracle Recruiting Cloud (Fusion HCM Candidate Experience):
#   GET https://{host}/hcmRestApi/resources/latest/recruitingCEJobRequisitions        (list)
#   GET https://{host}/hcmRestApi/resources/latest/recruitingCEJobRequisitionDetails  (detail)
# ---------------------------------------------------------------------------


class OracleRequisitionBrief(BaseModel):
    model_config = ConfigDict(extra="ignore")
    Id: str
    Title: str = ""


class OracleSearchResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    TotalJobsCount: int = 0
    requisitionList: list[OracleRequisitionBrief] = []


class OracleSearchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    items: list[OracleSearchResult] = []


class OracleRequisitionDetail(BaseModel):
    model_config = ConfigDict(extra="ignore")
    Id: str
    Title: str = ""
    ExternalDescriptionStr: str | None = None
    ExternalResponsibilitiesStr: str | None = None
    ExternalQualificationsStr: str | None = None
    CorporateDescriptionStr: str | None = None
    PrimaryLocation: str | None = None
    # "Remote", "Hybrid", "On-site" — with WorkplaceTypeCode ORA_REMOTE/ORA_HYBRID/ORA_ON_SITE.
    WorkplaceType: str | None = None
    JobSchedule: str | None = None
    JobType: str | None = None
    Department: str | None = None
    ExternalPostedStartDate: str | None = None


class OracleDetailResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    items: list[OracleRequisitionDetail] = []


# ---------------------------------------------------------------------------
# DirectEmployers career microsites:
#   GET https://prod-search-api.jobsyn.org/api/v1/solr/search?page={n}  (header x-origin: {host})
# ---------------------------------------------------------------------------


class DirectEmployersJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    guid: str
    title_exact: str = ""
    description: str | None = None
    location_exact: str | None = None
    job_type: str | None = None
    date_new: str | None = None


class DirectEmployersPagination(BaseModel):
    model_config = ConfigDict(extra="ignore")
    has_more_pages: bool = False


class DirectEmployersSearchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobs: list[DirectEmployersJob] = []
    pagination: DirectEmployersPagination = DirectEmployersPagination()


# ---------------------------------------------------------------------------
# Pinpoint: GET https://{company}.pinpointhq.com/postings.json  (every posting, one response)
# ---------------------------------------------------------------------------


class PinpointLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None
    city: str | None = None
    province: str | None = None


class PinpointDepartment(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None


class PinpointJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    department: PinpointDepartment | None = None


class PinpointPosting(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    title: str = ""
    url: str | None = None
    description: str | None = None
    key_responsibilities: str | None = None
    skills_knowledge_expertise: str | None = None
    benefits: str | None = None
    location: PinpointLocation | None = None
    # "remote", "hybrid" or "onsite".
    workplace_type: str | None = None
    employment_type_text: str | None = None
    compensation_visible: bool = False
    compensation_minimum: float | None = None
    compensation_maximum: float | None = None
    compensation_currency: str | None = None
    # "year", "month", "hour", ...
    compensation_frequency: str | None = None
    job: PinpointJob | None = None


class PinpointPostingsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    data: list[PinpointPosting] = []


# ---------------------------------------------------------------------------
# Gem: GET https://api.gem.com/job_board/v0/{board}/job_posts/  (top-level JSON array, every post)
# ---------------------------------------------------------------------------


class GemPlace(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str | None = None


class GemOffice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # The office's own label ("Seattle Hybrid", "Wilmington, NC "); `location` is where it is, and
    # is null on some offices.
    name: str | None = None
    location: GemPlace | None = None


class GemJobPost(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    title: str = ""
    absolute_url: str | None = None
    # Raw HTML, not entity-escaped like Greenhouse's.
    content: str | None = None
    # Empty on some posts, whose offices carry the location instead.
    location: GemPlace | None = None
    # "remote", "hybrid" or "in_office".
    location_type: str | None = None
    offices: list[GemOffice] = []
    departments: list[GemPlace] = []
    # "full_time", ...
    employment_type: str | None = None
    first_published_at: str | None = None
    updated_at: str | None = None


GemJobPostsAdapter = TypeAdapter(list[GemJobPost])


# ---------------------------------------------------------------------------
# BambooHR hosted careers page: GET https://{company}.bamboohr.com/careers/list, then
# GET .../careers/{id}/detail per posting
# ---------------------------------------------------------------------------


class BambooHRLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    city: str | None = None
    state: str | None = None
    # `atsLocation` names the country `country`; `location` names it `addressCountry`.
    country: str | None = None
    addressCountry: str | None = None


class BambooHRJobBrief(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    jobOpeningName: str = ""


class BambooHRListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    result: list[BambooHRJobBrief] = []


class BambooHRJobOpening(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobOpeningName: str = ""
    jobOpeningShareUrl: str | None = None
    description: str | None = None
    # Free text, e.g. "$120,000 - $140,000"; null when unpublished.
    compensation: str | None = None
    datePosted: str | None = None
    departmentLabel: str | None = None
    employmentStatusLabel: str | None = None
    # The office, when the role has one.
    location: BambooHRLocation | None = None
    # Where the employee may be, set instead of `location` on remote roles.
    atsLocation: BambooHRLocation | None = None
    # A code as a string; see jobscan.adapters.bamboohr for what is known of it.
    locationType: str | None = None


class BambooHRDetail(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobOpening: BambooHRJobOpening


class BambooHRDetailResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    result: BambooHRDetail
