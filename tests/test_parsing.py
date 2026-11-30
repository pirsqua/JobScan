from __future__ import annotations

import pytest

from jobscan.models import EmploymentType, RemoteScope, SalarySource, WorkplaceType
from jobscan.parsing import (
    annualize,
    normalize_employment_type,
    normalize_location,
    parse_salary_from_text,
    parse_workplace_type,
    resolve_salary,
)


class TestSalaryParsing:
    def test_dollar_range_with_commas(self):
        result = parse_salary_from_text(
            "The base salary range for this role is $170,000 - $210,000 per year."
        )
        assert result.salary_min == 170000
        assert result.salary_max == 210000
        assert result.salary_period == "year"
        assert result.salary_source == SalarySource.DESCRIPTION

    def test_k_suffix_range(self):
        result = parse_salary_from_text("Compensation: $170K-$210K USD annually")
        assert result.salary_min == 170000
        assert result.salary_max == 210000
        assert result.salary_currency == "USD"

    def test_em_dash_and_to_variants(self):
        assert parse_salary_from_text("Salary range: $150,000 to $190,000").salary_min == 150000
        assert parse_salary_from_text("Pay range $150,000—$190,000").salary_max == 190000

    def test_between_and_range(self):
        # Observed live (Yelp): only the low end was read, so a $112K-$269K band looked like a
        # flat $112K offer and was wrongly rejected as below the salary floor.
        result = parse_salary_from_text(
            "we expect the compensation range for this role to be between $112,000 and $269,000."
        )
        assert (result.salary_min, result.salary_max) == (112000, 269000)

    def test_and_without_between_is_not_a_range(self):
        result = parse_salary_from_text("Base salary is $120,000 and a $40,000 signing bonus.")
        assert (result.salary_min, result.salary_max) == (120000, 120000)

    def test_currency_code_before_each_bound(self):
        # Observed live (RealPage): "USD" between the dash and the second "$" hid the maximum.
        result = parse_salary_from_text("Pay Range USD $125,700.00 - USD $213,900.00 /Yr.")
        assert (result.salary_min, result.salary_max) == (125700, 213900)
        assert result.salary_currency == "USD"
        assert result.salary_period == "year"

    def test_hourly_range_detected(self):
        result = parse_salary_from_text("This contract role pays $85/hr - $100/hr")
        assert result.salary_period == "hour"
        assert result.salary_min == 85
        assert result.salary_max == 100

    def test_single_value_salary(self):
        result = parse_salary_from_text("Starting salary is $190,000 depending on experience.")
        assert result.salary_min == 190000
        assert result.salary_max == 190000

    def test_no_salary_present(self):
        result = parse_salary_from_text("We are looking for a great engineer to join our team.")
        assert result.salary_min is None
        assert result.salary_max is None
        assert result.salary_source == SalarySource.NONE

    def test_none_text(self):
        result = parse_salary_from_text(None)
        assert result.salary_source == SalarySource.NONE

    def test_prefers_salary_context_over_unrelated_dollar_amounts(self):
        text = (
            "We raised $150,000,000 in our Series C. "
            "The base salary range for this role is $175,000 - $205,000."
        )
        result = parse_salary_from_text(text)
        assert result.salary_min == 175000
        assert result.salary_max == 205000

    def test_ignores_implausible_amounts(self):
        # $1,500,000 is out of the plausible annual-salary band and should be skipped.
        result = parse_salary_from_text("Our company is valued at $1,500,000 - $2,500,000 today.")
        assert result.salary_min is None

    def test_distant_hourly_disclaimer_does_not_misclassify_a_real_annual_range(self):
        # Observed live (Sentry): a generic pay-transparency disclaimer mentioning "hourly" can
        # sit near-ish an actual annual range in the same sentence, causing the range to be
        # evaluated against hourly bounds ($15-$300) and discarded as implausible. Real text:
        text = (
            "This role focuses on cross-cutting projects that span multiple engineers and teams. "
            "The base salary range (or hourly wage range, if applicable) that the company "
            "reasonably expects to pay for this position is $155,000 to $400,000."
        )
        result = parse_salary_from_text(text)
        assert result.salary_min == 155000
        assert result.salary_max == 400000
        assert result.salary_period == "year"

    def test_hourly_indicator_immediately_adjacent_still_detected(self):
        # The fix must not lose genuine proximity-based hourly detection.
        text = "We raised $150,000,000 in funding. This contract role pays $85/hr - $100/hr."
        result = parse_salary_from_text(text)
        assert result.salary_period == "hour"
        assert result.salary_min == 85

    # Real wordings that the parser once misread, each of which rejected the posting outright
    # (as "no salary published" or as a max below $170,000) before any LLM saw it.
    def test_currency_code_after_each_bound_in_a_between_range(self):
        # 1Password: read as a flat $153,000 and rejected as below the minimum.
        result = parse_salary_from_text(
            "The annual base salary for this role is between $153,000 USD and $214,000 USD, plus benefits."
        )
        assert (result.salary_min, result.salary_max) == (153000, 214000)

    def test_words_between_between_and_the_first_number(self):
        # Relativity: read as a flat $126,000 and rejected as below the minimum.
        result = parse_salary_from_text(
            "The expected salary range for this role is between following values: $126,000 and "
            "$190,000 The final offered salary will be based on several factors."
        )
        assert (result.salary_min, result.salary_max) == (126000, 190000)

    def test_between_does_not_reach_into_another_sentence(self):
        result = parse_salary_from_text(
            "Time is split between teams. Base salary is $120,000 and a $40,000 signing bonus."
        )
        assert (result.salary_min, result.salary_max) == (120000, 120000)

    def test_extra_spaces_around_range_numbers(self):
        # Grafana and Affirm: double spaces from HTML-to-text conversion, read as no salary at all.
        grafana = parse_salary_from_text(
            "In the United States, the Base compensation range for this role is USD  174,986  - USD  209,983 ."
        )
        affirm = parse_salary_from_text(
            "USA base pay range (CA, WA, NY, NJ, CT) per year:\xa0 165,000\xa0 -\xa0 225,000"
        )
        assert (grafana.salary_min, grafana.salary_max) == (174986, 209983)
        assert (affirm.salary_min, affirm.salary_max) == (165000, 225000)

    def test_period_as_thousands_separator(self):
        # Grafana: "$185.334" was read as $185, so the range was dropped and the role rejected as a
        # flat $154,445.
        result = parse_salary_from_text(
            "In the US, the OTE/Base compensation range for this role is USD $154,445 - $185.334. Actual pay may vary."
        )
        assert (result.salary_min, result.salary_max) == (154445, 185334)

    def test_cents_are_still_cents(self):
        assert (parse_salary_from_text("Pay range: $150,000.00 - $185,000.00").salary_max) == 185000
        hourly = parse_salary_from_text("This contract role pays $85.50/hr - $100.25/hr")
        assert (hourly.salary_min, hourly.salary_max) == (85.5, 100.25)

    def test_k_written_once_applies_to_both_ends(self):
        result = parse_salary_from_text("Salary range: $170-210K")
        assert (result.salary_min, result.salary_max) == (170000, 210000)

    def test_highest_pay_zone_is_used_not_the_first_listed(self):
        # Twilio lists its lowest zone first; rejecting on it dropped roles whose Washington band
        # clears $170,000.
        text = (
            "Based in Colorado, Hawaii or Illinois: the pay range is $132,640.00 - $165,800.00. "
            "Based in New York, New Jersey, Washington State, or California: the pay range is $150,000.00 - $187,500.00."
        )
        result = parse_salary_from_text(text)
        assert (result.salary_min, result.salary_max) == (150000, 187500)

    def test_unrecognized_range_shape_keeps_its_ceiling(self):
        result = parse_salary_from_text(
            "The base salary is $150,000 for entry, rising to a base salary of $185,000."
        )
        assert (result.salary_min, result.salary_max) == (150000, 185000)

    def test_structured_takes_precedence_over_text(self):
        result = resolve_salary(
            150000,
            190000,
            "USD",
            "year",
            "This role pays $999,000 - $1,000,000 (typo in description).",
        )
        assert result.salary_min == 150000
        assert result.salary_max == 190000
        assert result.salary_source == SalarySource.STRUCTURED

    def test_structured_single_value_fills_max(self):
        result = resolve_salary(180000, None, "USD", "year", None)
        assert result.salary_min == 180000
        assert result.salary_max == 180000


class TestAnnualize:
    # The salary rule itself (reject only when the published maximum is below the floor) is
    # tested on apply_factual_filters in test_filters.py.
    def test_hourly_pay_is_annualized_at_2080_hours(self):
        assert annualize(85, "hour") == pytest.approx(176800)

    def test_annual_pay_and_none_pass_through(self):
        assert annualize(160000, "year") == 160000
        assert annualize(None, "year") is None


class TestLocationParsing:
    def test_explicit_remote_us(self):
        scope, _note = normalize_location("Remote - United States", None, None)
        assert scope == RemoteScope.REMOTE_US

    @pytest.mark.parametrize(
        "location", ["Remote (U.S.)", "U.S. Remote", "Remote, U.S", "Remote - North America"]
    )
    def test_us_spellings_with_periods_and_north_america_are_remote_us(self, location):
        # "Remote (U.S.)" used to fall through to UNKNOWN: a trailing \b after "U.S." never
        # matches before ")" or end-of-string.
        scope, _ = normalize_location(location, None, None)
        assert scope == RemoteScope.REMOTE_US

    def test_structured_remote_with_bare_remote_location(self):
        scope, _ = normalize_location("Remote", None, WorkplaceType.REMOTE)
        assert scope == RemoteScope.REMOTE_US

    def test_hybrid_explicit(self):
        scope, note = normalize_location("Hybrid - Seattle, WA", None, None)
        assert scope == RemoteScope.HYBRID
        assert note is not None

    def test_structured_hybrid_wins_over_an_office_location(self):
        # Observed live (Plaid on Ashby): workplaceType "Hybrid", location "San Francisco HQ" —
        # the location string alone looks like an ambiguous hub city, but the source's own field
        # settles it when the text never offers remote work.
        scope, _ = normalize_location(
            "San Francisco HQ", "Join the payments team in our HQ.", WorkplaceType.HYBRID
        )
        assert scope == RemoteScope.HYBRID

    def test_structured_onsite(self):
        scope, _ = normalize_location(
            "San Francisco, CA", "We love good tools.", WorkplaceType.ONSITE
        )
        assert scope == RemoteScope.ONSITE

    @pytest.mark.parametrize(
        "location, text, workplace",
        [
            # Radar (on-site label) and Check (hybrid label) were rejected as office roles though the
            # text offers remote work.
            (
                "New York ",
                "This role can either be in our NYC HQ or remote in the US.",
                WorkplaceType.ONSITE,
            ),
            (
                "New York City, NY",
                "Roles can be remote, hybrid, or based in one of our offices.",
                WorkplaceType.HYBRID,
            ),
        ],
    )
    def test_remote_text_contradicting_a_workplace_label_is_deferred(
        self, location, text, workplace
    ):
        scope, _ = normalize_location(location, text, workplace)
        assert scope == RemoteScope.UNKNOWN

    def test_hybrid_location_field_still_rejects_despite_remote_text(self):
        # You.com: "(Hybrid)" in the location is the posting's own statement, not just a label.
        scope, _ = normalize_location(
            "San Francisco (Hybrid)", "A stipend for our hybrid/remote team.", WorkplaceType.HYBRID
        )
        assert scope == RemoteScope.HYBRID

    def test_no_remote_mention_anywhere_is_onsite(self):
        # Observed live (Fivetran, Greenhouse): a city location and a full description that never
        # mentions remote work — not a remote posting, so it shouldn't reach the LLM at all.
        scope, note = normalize_location(
            "Oakland, California, United States",
            "Build metadata services in Java and Python.",
            None,
        )
        assert scope == RemoteScope.ONSITE
        assert "never mentions remote" in note

    @pytest.mark.parametrize(
        "location", ["USA", "United States", "U.S.", " united states of america "]
    )
    def test_country_only_location_is_deferred_not_onsite(self, location):
        # Observed live (Seesaw, Greenhouse): location "USA", a home-office stipend, and no word
        # "remote" anywhere. A bare country ties the role to no office, so the LLM decides.
        scope, note = normalize_location(
            location, "Benefits include a Home Office Setup Stipend.", None
        )
        assert scope == RemoteScope.UNKNOWN
        assert "only the country" in note

    def test_country_only_location_still_follows_a_structured_onsite_label(self):
        scope, _ = normalize_location("United States", "Build services.", WorkplaceType.ONSITE)
        assert scope == RemoteScope.ONSITE

    def test_empty_posting_with_no_remote_signal_is_onsite(self):
        scope, _ = normalize_location("", None, None)
        assert scope == RemoteScope.ONSITE

    def test_city_location_with_remote_option_in_text_is_deferred(self):
        # Observed live (SeatGeek): "New York, New York" location, but the text offers "as many
        # days a week in the office as you'd like or 100% remotely" — genuine remote eligibility
        # only the LLM can confirm, so it must NOT be classified on-site from the city alone.
        scope, _ = normalize_location(
            "New York, New York",
            "Work as many days in the office as you'd like or 100% remotely.",
            None,
        )
        assert scope == RemoteScope.UNKNOWN

    def test_state_explicitly_excluded(self):
        scope, note = normalize_location(
            "Remote (US)", "This role is remote, except for candidates based in Washington.", None
        )
        assert scope == RemoteScope.REMOTE_US_RESTRICTED
        assert "Washington" in note

    def test_remote_tied_to_ambiguous_us_hub_city_is_deferred_not_rejected(self):
        # A remote posting naming a specific U.S. hub city (common when a company lists its HQ
        # alongside nationwide remote eligibility) is a judgment call, not a safe rejection.
        scope, note = normalize_location(
            "Remote - San Francisco Bay Area", None, WorkplaceType.REMOTE
        )
        assert scope == RemoteScope.UNKNOWN
        assert "ambiguous" in note

    def test_remote_tied_to_non_us_location_is_restricted(self):
        scope, note = normalize_location("Remote - Canada", None, WorkplaceType.REMOTE)
        assert scope == RemoteScope.REMOTE_US_RESTRICTED
        assert "non-U.S." in note

    def test_remote_tied_to_uk_city_is_restricted(self):
        scope, _ = normalize_location("London, UK (Remote)", None, WorkplaceType.REMOTE)
        assert scope == RemoteScope.REMOTE_US_RESTRICTED

    def test_washington_dc_exclusion_does_not_exclude_washington_state(self):
        # Samsara: this sentence rejected every Samsara posting as excluding Washington State.
        text = (
            "This position open to candidates residing in the US except the San Francisco Bay Metro "
            "Area, NYC Metro Area, and Washington, D.C. Metro Area."
        )
        scope, _ = normalize_location("Remote - US", text, WorkplaceType.REMOTE)
        assert scope == RemoteScope.REMOTE_US

    def test_distributed_location_is_remote(self):
        # Cloudflare's word for remote; read as a posting that never mentions remote work.
        scope, _ = normalize_location("Distributed", "Build the security platform.", None)
        assert scope == RemoteScope.REMOTE_US

    @pytest.mark.parametrize(
        "location, workplace",
        [
            ("United States (Remote)", WorkplaceType.HYBRID),
            ("Remote or Hybrid - Seattle, WA", None),
        ],
    )
    def test_remote_location_contradicting_a_hybrid_label_is_deferred(self, location, workplace):
        scope, _ = normalize_location(location, None, workplace)
        assert scope == RemoteScope.UNKNOWN

    @pytest.mark.parametrize(
        "location",
        ["Remote - New Mexico", "Remote - Toronto or Seattle, WA", "Remote - Dublin, OH"],
    )
    def test_non_us_word_in_a_location_that_names_a_us_state_is_not_restricted(self, location):
        scope, _ = normalize_location(location, None, WorkplaceType.REMOTE)
        assert scope != RemoteScope.REMOTE_US_RESTRICTED

    def test_canadian_provinces_with_or_are_still_restricted(self):
        # "OR" here is the word, not Oregon.
        scope, _ = normalize_location(
            "Remote - Ontario OR British Columbia", None, WorkplaceType.REMOTE
        )
        assert scope == RemoteScope.REMOTE_US_RESTRICTED


class TestWorkplaceTypeParsing:
    @pytest.mark.parametrize(
        "label, expected",
        [
            # Every vocabulary observed live across the registry's ATSs.
            ("Remote", WorkplaceType.REMOTE),
            ("Hybrid", WorkplaceType.HYBRID),
            ("OnSite", WorkplaceType.ONSITE),  # Ashby
            ("remote", WorkplaceType.REMOTE),
            ("onsite", WorkplaceType.ONSITE),
            ("unspecified", None),  # Lever
            ("REMOTE", WorkplaceType.REMOTE),
            ("ON_SITE", WorkplaceType.ONSITE),
            ("HYBRID", WorkplaceType.HYBRID),  # Rippling
            ("Remote only", WorkplaceType.REMOTE),
            ("Hybrid (Remote/Office)", WorkplaceType.HYBRID),  # Avature
            ("Office/Site only", WorkplaceType.ONSITE),
            ("TELECOMMUTE", WorkplaceType.REMOTE),  # schema.org JSON-LD
            (None, None),
            ("", None),
        ],
    )
    def test_labels(self, label, expected):
        assert parse_workplace_type(label) == expected


class TestEmploymentTypeParsing:
    def test_full_time(self):
        assert normalize_employment_type("Full-time") == EmploymentType.FULL_TIME

    def test_contract(self):
        assert normalize_employment_type("Contract") == EmploymentType.CONTRACT

    def test_contractor_variant(self):
        assert normalize_employment_type("Contractor") == EmploymentType.CONTRACT

    def test_part_time(self):
        assert normalize_employment_type("Part-Time") == EmploymentType.PART_TIME

    def test_intern(self):
        assert normalize_employment_type("Internship") == EmploymentType.INTERN

    def test_unknown_when_blank(self):
        assert normalize_employment_type(None) == EmploymentType.UNKNOWN

    def test_unknown_when_unrecognized(self):
        assert normalize_employment_type("Freelance Gig") == EmploymentType.UNKNOWN
