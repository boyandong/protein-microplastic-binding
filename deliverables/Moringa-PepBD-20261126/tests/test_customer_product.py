"""Product contract: endpoint isolation, unknowns, customer constraints and HTTP."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request as HTTPRequest, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psbinder.product.core import Request, catalog, load_bank, recommend, resource
from psbinder.product.evaluation import evaluate_panel
from psbinder.product.report import report_html, write_report
from psbinder.product.server import create_server

SEQUENCE = "ACDEFGHIKLMNPQRSTVWY" * 3


def query(**kwargs):
    return {"sequence": SEQUENCE, "materials": ["PS", "PE", "PET", "PMMA"], "diameter_um": 1,
            "ph": 7.0, "ionic_strength_m": 0.01, "max_tests": 2, **kwargs}


def direct_record(direction="supports", **kwargs):
    return {"id": "case1", "study_id": "independent1", "source_id": "shikiya2013", "review_status": "reviewed",
            "protein_name": "test fixture", "sequence": SEQUENCE, "sequence_provenance": "experimental_construct",
            "endpoint": "direct_adsorption", "direction": direction, "polymer": "PS", "form": "particle",
            "functional_group": "none", "diameter_nm": 1000,
            "conditions": {"ph": 7, "ionic_strength_m": 0.01, "temperature_c": 25, "buffer": "test buffer",
                           "protein_concentration_mg_ml": 0.1, "plastic_concentration_mg_ml": 0.1, "incubation_time_h": 1},
            "method": "synthetic contract fixture, not experimental evidence", "locator": "fixture", "limitations": [], **kwargs}


def complete_query(**kwargs):
    return query(temperature_c=25, buffer="test buffer", protein_concentration_mg_ml=0.1,
                 plastic_concentration_mg_ml=0.1, incubation_time_h=1, **kwargs)


def bank(*records):
    return {"version": "test-only", "records": list(records)}


@pytest.mark.parametrize("change", [{"sequence": "AAAAAX"}, {"sequence": ">a\nAAAAA\n>b\nAAAAA"},
    {"ph": float("nan")}, {"ionic_strength_m": float("inf")}, {"diameter_um": 0}, {"ph": True},
    {"max_tests": 1.5}, {"materials": []}, {"materials": ["PS", "PS"]}, {"materials": ["UNKNOWN"]},
    {"preference": "save-science"}, {"surface_charge": 0}, {"material_options": {"PS": {"available": "false"}}},
    {"material_options": {"PE": {"zeta_mv": 999}}}])
def test_invalid_inputs_rejected(change):
    with pytest.raises(ValueError):
        recommend(query(**change))


def test_single_fasta_normalization_and_units():
    request = Request.from_dict(query(sequence=">actual\nacdef\n ghikl*"))
    assert request.sequence == "ACDEFGHIKL"
    assert recommend(query())["results"][0]["material"]["diameter_nm"] == 1000


def test_unknown_charge_is_not_zero_or_measured():
    result = recommend(query())
    for row in result["results"]:
        assert row["material"]["zeta_mv"] is None
        assert row["material"]["charge_source"] == "unknown"
        assert row["probability"] is None
        assert row["predicted_adsorption_amount"] is None
        assert row["compatibility"]["electrostatic"] == "unknown"


def test_accession_name_does_not_override_sequence():
    first = recommend(query(protein_name="C0HKC5"))
    second = recommend(query(protein_name="P00698"))
    assert first["selected_materials"] == second["selected_materials"]
    assert all(r["evidence_state"] == "untested" for r in second["results"])


def test_sulfate_reference_is_not_unmodified_evidence():
    sequence = resource("evidence.json")["records"][0]["sequence"]
    result = recommend(query(sequence=sequence))
    ps = next(r for r in result["results"] if r["material"]["id"] == "PS")
    assert ps["independent_comparable_studies"] == 0
    assert any("表面修饰" in gap for gap in ps["evidence"][0]["gaps"])
    assert "文献未提供已核对的实际构建序列" in ps["evidence"][0]["gaps"]


def test_direct_support_requires_all_conditions():
    record = direct_record()
    complete = recommend(complete_query(), evidence=bank(record))
    ps = next(r for r in complete["results"] if r["material"]["id"] == "PS")
    assert ps["evidence_state"] == "supported" and ps["scientific_tier"] == 0
    incomplete = recommend(query(), evidence=bank(record))
    assert all(r["scientific_tier"] != 0 for r in incomplete["results"])


@pytest.mark.parametrize("endpoint", ["corona_enrichment", "removal", "simulation", "aggregation", "peptide_binding"])
def test_other_endpoints_cannot_become_direct_support(endpoint):
    result = recommend(complete_query(), evidence=bank(direct_record(endpoint=endpoint)))
    assert all(row["evidence_state"] != "supported" for row in result["results"])


def test_conflicts_and_independent_study_count():
    first = direct_record()
    duplicate = direct_record(id="another-row")
    result = recommend(complete_query(), evidence=bank(first, duplicate))
    ps = next(r for r in result["results"] if r["material"]["id"] == "PS")
    assert ps["independent_comparable_studies"] == 1
    opposite = direct_record("opposes", id="negative", study_id="independent2")
    result = recommend(complete_query(), evidence=bank(first, opposite))
    ps = next(r for r in result["results"] if r["material"]["id"] == "PS")
    assert ps["evidence_state"] == "conflicting" and not ps["selected"]


def test_unreviewed_rows_ignored_and_no_evidence_is_not_negative():
    result = recommend(query(), evidence=bank(direct_record(review_status="unreviewed")))
    assert all(r["evidence_state"] == "untested" and not r["evidence"] for r in result["results"])


def test_cost_changes_scheduling_not_scientific_tier():
    options = {"PE": {"relative_cost": 10}, "PS": {"relative_cost": 1}, "PET": {"relative_cost": 5}}
    normal = recommend(query(material_options=options))
    cheaper = recommend(query(material_options=options, preference="lower_cost"))
    assert cheaper["selected_materials"][0] == "PS"
    assert {r["material"]["id"]: r["scientific_tier"] for r in normal["results"]} == {r["material"]["id"]: r["scientific_tier"] for r in cheaper["results"]}
    assert any("相对成本" in r["schedule_reason"] for r in cheaper["results"] if r["selected"])


def test_unavailable_material_and_budget_respected():
    result = recommend(query(max_tests=1, material_options={"PE": {"available": False}}))
    assert len(result["selected_materials"]) == 1
    assert "PE" not in result["selected_materials"]


def test_unknown_only_no_fake_shortlist():
    result = recommend(query(sequence="DDDDDEEEEE", materials=["PMMA", "PVC"]))
    assert result["selected_materials"] == []
    assert all(r["evidence_state"] == "untested" for r in result["results"])


def test_sequence_condition_and_materials_affect_judgment():
    result = recommend(query(sequence="KKKKKFFFFF", material_options={"PS": {"zeta_mv": 30}, "PE": {"zeta_mv": -30}}))
    ps = next(r for r in result["results"] if r["material"]["id"] == "PS")
    pe = next(r for r in result["results"] if r["material"]["id"] == "PE")
    assert ps["compatibility"]["electrostatic"] == "potential_opposition"
    assert pe["compatibility"]["electrostatic"] == "potential_support"
    assert not ps["selected"]


def test_report_escapes_customer_text_and_exports(tmp_path):
    result = recommend(query(protein_name='<script>alert(1)</script>'))
    html = report_html(result)
    assert '<script>alert(1)</script>' not in html
    assert '&lt;script&gt;' in html
    write_report(result, tmp_path)
    assert json.loads((tmp_path / "recommendation.json").read_text(encoding="utf-8"))["input_sha256"] == result["input_sha256"]
    assert (tmp_path / "shortlist.csv").is_file()


def test_evidence_fingerprint_changes_and_request_is_not_mutated():
    payload = query()
    before = copy.deepcopy(payload)
    one = recommend(payload, evidence=bank())
    two = recommend(payload, evidence=bank(direct_record()))
    assert one["evidence_sha256"] != two["evidence_sha256"]
    assert before == payload


def test_packaged_bank_validates():
    records, sources = load_bank()
    assert len(records) == 1 and len(sources) == 3
    assert all('zeta_mv' not in material for material in catalog()["materials"])


def test_custom_source_schema_rejects_duplicate_ids():
    source = {"id": "same", "title": "Fixture", "url": "https://example.org"}
    with pytest.raises(ValueError):
        load_bank(bank(), {"sources": [source, source]})


@pytest.fixture
def server():
    service = create_server(0)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{service.server_address[1]}"
    service.shutdown()
    service.server_close()
    thread.join(3)


def test_http_success_and_invalid_inputs(server):
    req = HTTPRequest(server + '/api/recommend', data=json.dumps(query()).encode(),
                      headers={"Content-Type": "Application/JSON; charset=utf-8"})
    with urlopen(req) as response:
        assert response.status == 200
        assert json.load(response)["selected_materials"]
        assert response.headers['Cache-Control'] == 'no-store'
    invalid = HTTPRequest(server + '/api/recommend', data=b'{"sequence":"X"}', headers={"Content-Type": "application/json"})
    with pytest.raises(HTTPError) as exc:
        urlopen(invalid)
    assert exc.value.code == 400


@pytest.mark.parametrize("body,status", [
    (b"", 400),
    (b" " * 65537, 413),
    (b'{"sequence":"ACDEFG","ph":' + b"1" + b"0" * 400 + b"}", 400),
    (b'{"sequence":"ACDEFG","protein_name":"\\ud800"}', 400),
    (b'{"sequence":"ACDEFG","sequence":"HIKLMN"}', 400),
    (b'{"sequence":"ACDEFG","material_options":' + b"[" * 1200 + b"0" + b"]" * 1200 + b"}", 400),
    ('{"sequence":"ACDEFGß"}'.encode("utf-8"), 400),
], ids=["empty", "too-large", "integer-overflow", "invalid-unicode", "duplicate-key", "deep-json", "non-ascii-sequence"])
def test_http_input_edges_return_json(server, body, status):
    req = HTTPRequest(server + "/api/recommend", data=body, headers={"Content-Type": "application/json"})
    with pytest.raises(HTTPError) as exc:
        urlopen(req)
    with exc.value as response:
        assert response.code == status
        assert isinstance(json.load(response)["error"], str)


def test_http_rejects_cross_origin(server):
    req = HTTPRequest(server + '/api/recommend', data=json.dumps(query()).encode(), headers={"Content-Type": "application/json", "Origin": "https://other.example"})
    with pytest.raises(HTTPError) as exc:
        urlopen(req)
    assert exc.value.code == 403


@pytest.mark.parametrize('field,value', [('functional_group', []), ('preference', {}),
    ('material_options', {'PS': {'functional_group': []}})])
def test_http_rejects_structural_type_errors(server, field, value):
    payload = query()
    payload[field] = value
    req = HTTPRequest(server + '/api/recommend', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with pytest.raises(HTTPError) as exc:
        urlopen(req)
    assert exc.value.code == 400


def test_http_no_arbitrary_files(server):
    with urlopen(server + '/') as response:
        assert 'Material Match' in response.read().decode()
    with pytest.raises(HTTPError) as exc:
        urlopen(server + '/../../README.md')
    assert exc.value.code == 404


def test_http_catalog_and_health_match_documentation(server):
    with urlopen(server + "/api/catalog") as response:
        assert json.load(response) == catalog()
    with urlopen(server + "/health") as response:
        assert json.load(response) == {"status": "ok", "storage": "none", "network_retrieval": False}


def test_customer_dispatch_has_no_numpy_dependency():
    script = "import sys;sys.path.insert(0,'src');from psbinder.dispatch import main;main(['catalog']);assert 'numpy' not in sys.modules"
    result = subprocess.run([sys.executable, '-B', '-S', '-c', script], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr


def test_frozen_panel_requires_outcomes_for_all_materials():
    panel = {"protocol": {"endpoint": "direct_adsorption", "readout": "test fixture", "positive_definition": "fixture threshold",
             "frozen_before_outcomes": True, "material_only_order": ["PS", "PE", "PET", "PMMA"]},
             "cases": [{"id": "case", "study_id": "new", "request": query(), "observed": {"PS": True, "PE": False}}]}
    with pytest.raises(ValueError):
        evaluate_panel(panel)
    panel['cases'][0]['observed'] = {"PS": True, "PE": False, "PET": True, "PMMA": False}
    result = evaluate_panel(panel)
    assert result['means']['random_expected_hits_per_budget'] == 0.5
    assert result['release_gate_passed'] is False
    assert result['cases'][0]['withheld_same_study_and_exact_sequence']


def test_validation_template_is_not_actual_data():
    panel = json.loads((ROOT/'examples/customer_validation_template.json').read_text(encoding='utf-8'))
    with pytest.raises(ValueError):
        evaluate_panel(panel)
