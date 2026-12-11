"""V19.7 regression tests. A FAKE model is used: these tests check the Python layer, prompt assembly and source isolation.
They are NOT live Qwen/Gemma inference tests."""
import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tsow import rules, extractor as ex
from tsow.compare import build_review, initial_values, combine, build_provenance
from tsow.pipeline import run_extraction
ex.SPLIT_NARRATIVE_CALL = False   # tests assume one call per source unless a test turns the split on


class FakeLLM:
    model, max_tokens, num_ctx = "fake", 4096, 16384

    def __init__(self, responder=None):
        self.responder, self.calls = responder, []

    def chat_json(self, messages, schema, name="x"):
        self.calls.append(messages)
        doc = messages[1]["content"].split("DOCUMENT START", 1)[1].split("DOCUMENT END", 1)[0]
        out = {k: {"value": [] if k in ex.ARRAY_FIELDS else "", "evidence": ""} for k in schema["properties"]}
        for k, v in (self.responder(doc) if self.responder else {}).items():
            out[k] = {"value": v, "evidence": ""}
        return out, {}


def run_one(source, text, resp):
    return ex.extract_source(source, text, "", FakeLLM(lambda d: resp), "4B")["fields"]


class Metrics(unittest.TestCase):
    def test_names_only_from_criteria(self):
        sc = "- p95 latency < 80 ms at 16 concurrent users\n- Accuracy >= 95%"
        self.assertEqual(rules.metrics_from_success_criteria(sc), ["p95 latency", "Accuracy"])

    def test_metrics_follow_success_criteria(self):
        sc = "- p95 latency < 80 ms at 16 concurrent users\n- Accuracy >= 95%"
        val, acts = rules.align_metrics(sc, "Latency\nThroughput\nAccuracy")
        self.assertEqual(val, "- p95 latency\n- Accuracy")
        self.assertTrue(any("Throughput" in a for a in acts))

    def test_metrics_derived_when_model_returned_none(self):
        val, _ = rules.align_metrics("Reduce p99 latency below 200 ms", "")
        self.assertEqual(val, "p99 latency")

    def test_no_criteria_keeps_names_without_numbers(self):
        self.assertEqual(rules.clean_value("performance_metrics", ["p95 latency < 80 ms", "throughput"]), "- p95 latency\n- Throughput")

    def test_extract_source_aligns(self):
        f = run_one("transcript", "We target p95 latency below 80 ms and accuracy of at least 95 percent. Throughput was discussed.",
                    {"success_criteria": ["p95 latency below 80 ms", "Accuracy >= 95%"], "performance_metrics": ["Latency", "Throughput"]})
        self.assertEqual(f["performance_metrics"]["value"], "- p95 latency\n- Accuracy")
        self.assertIn("80 ms", f["success_criteria"]["value"])
        self.assertNotIn("80", f["performance_metrics"]["value"])

    def test_consistency_check(self):
        ok, expected, missing, extra = rules.metrics_consistency("p95 latency < 80 ms", "Throughput")
        self.assertFalse(ok); self.assertEqual(missing, ["p95 latency"]); self.assertEqual(extra, ["Throughput"])

    def test_review_preselects_metrics_from_criteria_source(self):
        up = run_one("user_prompt", "Target p95 latency below 50 ms.", {"success_criteria": ["p95 latency below 50 ms"]})
        tr = run_one("transcript", "We measure throughput. Target accuracy >= 90%.", {"success_criteria": ["Accuracy >= 90%"], "performance_metrics": ["Throughput"]})
        res = {"user_prompt": {"fields": up}, "transcript": {"fields": tr}}
        rev = build_review(res)
        self.assertEqual(rev["success_criteria"]["preselect"], "user_prompt")
        self.assertEqual(rev["performance_metrics"]["preselect"], "user_prompt")
        self.assertEqual(initial_values(rev)["performance_metrics"], "p95 latency")


class BU(unittest.TestCase):
    CASES = [("The engagement is assigned to Intel Cloud BU.", "Cloud"), ("Aligned under Edge BU.", "Edge"),
             ("This engagement spans Cloud and Edge BU.", "Cloud, Edge"), ("The product is hosted on AWS.", ""),
             ("The solution runs on-premises.", ""), ("AI workload is Edge AI.", ""), ("Uses Intel Xeon.", ""),
             ("Our customer's Cloud business unit uses the pilot.", ""), ("Intel BU: Cloud / Edge", ""),
             ("BU: Cloud. Later we agreed BU: Edge.", "")]

    def test_explicit_bu(self):
        for text, want in self.CASES:
            self.assertEqual(rules.explicit_bu(text)[0], want, text)

    def test_explicit_overrides_model_and_sets_basis(self):
        f = run_one("transcript", "Aligned under Edge BU. The product is hosted on AWS.", {"bu": "Cloud"})
        self.assertEqual(f["bu"]["value"], "Edge"); self.assertEqual(f["bu"]["bu_basis"], "explicit")

    def test_inferred_is_labelled(self):
        f = run_one("questionnaire", "Deployment: AWS", {"bu": "Cloud"})
        self.assertEqual(f["bu"]["value"], "Cloud"); self.assertEqual(f["bu"]["bu_basis"], "deployment_inferred")


class CRM(unittest.TestCase):
    def test_cases(self):
        cases = {"Salesforce ID: 0035g00000AbCdEfGh": "0035g00000AbCdEfGh", "Contact 003Hn00001AbCdEAAZ here": "003Hn00001AbCdEAAZ",
                 "https://x.lightning.force.com/lightning/r/Contact/003Hn00001AbCdEAAZ/view.": "https://x.lightning.force.com/lightning/r/Contact/003Hn00001AbCdEAAZ/view",
                 "Meeting ID: 123456789012345": "", "no id": ""}
        for t, want in cases.items():
            self.assertEqual(rules.scan_crm(t), want, t)

    def test_user_prompt_crm_is_python_not_llm(self):
        self.assertNotIn("crm_contact", ex.LLM_FIELDS)
        f = run_one("user_prompt", "Company is Acme. Salesforce ID: 0035g00000AbCdEfGh", {"company_name": "Acme"})
        self.assertEqual(f["crm_contact"]["value"], "0035g00000AbCdEfGh")


class Guards(unittest.TestCase):
    def g(self, key, value, src):
        v, _ = ex._source_guard(key, rules.clean_value(key, value), src)
        return v

    def test_product(self):
        self.assertEqual(self.g("product_name", "RoadSight", "We call it Road Sight."), "RoadSight")
        self.assertEqual(self.g("product_name", "AI", "we maintain it"), "")
        self.assertEqual(self.g("product_name", "A platform that detects road incidents in real time video", "road incidents"), "")

    def test_company_only_prompt_leaves_rest_empty(self):
        f = run_one("user_prompt", "The ISV is Acme Corp.", {"company_name": "Acme Corp"})
        self.assertEqual(f["company_name"]["value"], "Acme Corp")
        for k in ("product_name", "bu", "intel_software_stack", "model_optimizations", "dependencies", "crm_contact"):
            self.assertEqual(f[k]["value"], "", k)

    def test_contacts(self):
        src = "Sonali Singh (Intel) and Rahul Mehta spoke. Intel was represented."
        self.assertEqual(self.g("intel_contact", "Sonali Singh (Intel)", src), "Sonali Singh (Intel)")
        self.assertEqual(self.g("isv_contact", "Rahul Mehta (CTO)", src), "Rahul Mehta")
        self.assertEqual(self.g("isv_contact", "Invented Person", src), "")
        self.assertEqual(self.g("intel_contact", "Rahul Mehta", "Rahul Mehta attended."), "")
        self.assertEqual(self.g("isv_contact", "Jane Doe (VP, Engineering)", "Jane Doe is VP, Engineering."), "Jane Doe (VP, Engineering)")

    def test_software(self):
        src = "We use OpenVINO Model Server, IPEX, Optimum Intel and PyTorch on Xeon."
        self.assertEqual(self.g("intel_software_stack", ["OpenVINO Model Server", "Intel Extension for PyTorch", "Optimum Intel", "PyTorch", "Intel Xeon"], src),
                         "OpenVINO Model Server, Intel Extension for PyTorch (IPEX), Optimum Intel")
        self.assertEqual(self.g("intel_software_stack", ["OpenVINO"], "No Intel tools mentioned"), "")

    def test_precision(self):
        self.assertEqual(self.g("model_optimizations", ["W4A16", "INT8", "BF16"], "We run W4A16 and INT8 only. PRINT8 is unrelated."), "W4A16, INT8")
        self.assertEqual(self.g("model_optimizations", ["INT8", "FP16"], "Quantization is planned."), "")

    def test_workload(self):
        self.assertEqual(self.g("ai_workload", ["LLM", "BioBERT", "Time-series", "CV"], "chat assistant"), "LLM")
        self.assertEqual(self.g("ai_workload", ["GNN", "NLP"], "a temporal graph network TGN for text"), "GNN, NLP")

    def test_dependencies(self):
        f = run_one("transcript", "The client will share benchmark scripts. A virtual machine is needed.",
                    {"dependencies": ["Availability of client benchmarks/client scripts", "Virtual machine availability", "TSE-led optimization", "Hardware availability"]})
        self.assertEqual(f["dependencies"]["value"], "- Availability of client benchmarks/client scripts\n- Virtual machine availability")
        self.assertEqual(run_one("user_prompt", "Nothing about prerequisites.", {})["dependencies"]["value"], "")
        self.assertEqual(rules.clean_value("dependencies", "Availability of client benchmark scripts"), ["Availability of client benchmarks/client scripts"])
        self.assertEqual(rules.clean_value("dependencies", "TSE-led optimization is not needed"), [])


class Defaults(unittest.TestCase):
    def test_conditions(self):
        d = rules.derive_defaults({"ai_workload": "CV", "intel_target_hardware": "Intel Xeon 6"})
        self.assertEqual(d["model_optimizations"]["value"], "INT4, INT8, FP16, FP32")  # CV beats Xeon
        d = rules.derive_defaults({"ai_workload": "NLP", "intel_target_hardware": "Intel Xeon 6"})
        self.assertEqual(d["model_optimizations"]["value"], "INT4, INT8")
        d = rules.derive_defaults({"ai_workload": "LLM", "intel_target_hardware": ""})
        self.assertEqual(d["model_optimizations"]["value"], "INT8, FP16, FP32")
        self.assertEqual(rules.derive_defaults({"ai_workload": "NLP"}), {})

    def test_never_overwrite_and_never_bu_or_dependencies(self):
        d = rules.derive_defaults({"ai_workload": "CV", "model_optimizations": "INT8", "intel_software_stack": "OpenVINO", "intel_target_hardware": "Intel Core Ultra"})
        self.assertEqual(d, {})
        d = rules.derive_defaults({"ai_workload": "CV", "intel_target_hardware": "Intel Core Ultra AI PC"})
        self.assertNotIn("bu", d); self.assertNotIn("dependencies", d)

    def test_software_defaults_use_target_hardware_only(self):
        self.assertEqual(rules.derive_defaults({"intel_target_hardware": "Intel Xeon 6 with NVIDIA H100"}).get("intel_software_stack"), None)
        d = rules.derive_defaults({"intel_target_hardware": "Intel Xeon 6 with 2x Intel Arc B60"})
        self.assertEqual(d["intel_software_stack"]["value"], "LLM-Scaler")
        d = rules.derive_defaults({"intel_target_hardware": "Intel Core Ultra laptop"})
        self.assertEqual(d["intel_software_stack"]["value"], "OpenVINO")
        self.assertEqual(rules.derive_defaults({"ai_workload": "NLP", "intel_target_hardware": ""}), {})

    def test_default_is_marked_recommendation(self):
        d = rules.derive_defaults({"ai_workload": "CV"})["model_optimizations"]
        self.assertEqual((d["origin"], d["source_confirmed"]), ("python_default", False))

    def test_review_default_and_provenance(self):
        tr = run_one("transcript", "We process camera video with Intel Xeon 6.", {"ai_workload": ["CV"], "intel_target_hardware": ["Intel Xeon 6"]})
        rev = build_review({"transcript": {"fields": tr}})
        self.assertEqual(rev["model_optimizations"]["status"], "rule default")
        vals = initial_values(rev)
        prov = build_provenance({"review": rev}, vals)
        self.assertEqual(prov["model_optimizations"]["origin"], "python_default")
        self.assertEqual(prov["ai_workload"]["origin"], "source:transcript")
        vals["ai_workload"] = "LLM"
        self.assertTrue(build_provenance({"review": rev}, vals)["ai_workload"]["manually_edited"])


class Compare(unittest.TestCase):
    def test_combine_keeps_distinct_numbers(self):
        out = combine(["p95 latency < 80 ms", "p95 latency < 80 ms at 16 users", "p95 latency < 100 ms"])
        self.assertIn("p95 latency < 100 ms", out); self.assertIn("at 16 users", out)
        self.assertEqual(out.count("80 ms\n") + out.count("80 ms at"), 1)


class Prompt(unittest.TestCase):
    def test_prompt_is_compact_and_has_no_crm_or_defaults(self):
        for prof, limit in (("4B", 14000), ("7B_14B", 16000)):
            m = ex.build_messages("Meeting Transcript", "notes", "DOC", ex.LLM_FIELDS, prof, True)
            body = "\n".join(x["content"] for x in m)
            self.assertLess(len(m[1]["content"]), limit, prof)
            self.assertNotIn('"crm_contact"', body)
            self.assertNotIn("apply approved post-merge defaults", body.lower())


class Isolation(unittest.TestCase):
    def test_three_sources_are_isolated_and_work_together(self):
        texts = {"user_prompt": "UPMARK Company is Acme. Salesforce ID: 0035g00000AbCdEfGh",
                 "questionnaire": "QMARK Company: Acme\nProduct: RoadSight\nDeployment: AWS",
                 "transcript": "TMARK Sonali Singh (Intel): we target p95 latency below 80 ms. Aligned under Cloud BU."}
        llm = FakeLLM(lambda d: {"company_name": "Acme"})
        run = run_extraction({k: (v, k + ".txt") for k, v in texts.items()}, llm, profile="4B", save=False)
        self.assertEqual(len(llm.calls), 3)
        for call in llm.calls:
            body = call[1]["content"].split("DOCUMENT START", 1)[1]
            self.assertEqual(sum(m in body for m in ("UPMARK", "QMARK", "TMARK")), 1)
        self.assertEqual(run["initial_values"]["crm_contact"], "0035g00000AbCdEfGh")
        self.assertEqual(run["initial_values"]["company_name"], "Acme")


class V1971Regression(unittest.TestCase):
    def test_metrics_follow_lower_priority_source_that_has_success_criteria(self):
        up = run_one("user_prompt", "We will measure throughput.", {"performance_metrics": ["Throughput"]})
        tr = run_one("transcript", "Target p95 latency below 80 ms.", {"success_criteria": ["p95 latency below 80 ms"]})
        rev = build_review({"user_prompt": {"fields": up}, "transcript": {"fields": tr}})
        self.assertEqual(rev["success_criteria"]["preselect"], "transcript")
        self.assertEqual(rev["performance_metrics"]["preselect"], "transcript")
        self.assertEqual(initial_values(rev)["performance_metrics"], "p95 latency")
        self.assertEqual(list(rev), ex.FIELD_ORDER)   # UI/JSON field order is unchanged

    def test_conflicting_explicit_bu_is_blank_whatever_the_model_says(self):
        for answer in ("Cloud", "Edge", "Cloud, Edge"):
            f = run_one("transcript", "BU: Cloud. Later we agreed BU: Edge.", {"bu": answer})
            self.assertEqual(f["bu"]["value"], "", answer)
            self.assertTrue(any("conflicting" in a for a in f["bu"]["python_processing"]["actions"]))

    def test_examples_only_in_7b_profile_and_never_stale(self):
        m4 = ex.build_messages("Meeting Transcript", "n", "DOC", ex.LLM_FIELDS, "4B", True)[1]["content"]
        m7 = ex.build_messages("Meeting Transcript", "n", "DOC", ex.LLM_FIELDS, "7B_14B", True)[1]["content"]
        self.assertNotIn("Example (fictional", m4)
        self.assertIn("Example (fictional, format only; never copy it)", m7)
        for body in (m4, m7):
            self.assertNotIn("5003000000000duI000", body); self.assertNotIn("Acme Vision Agent", body)


QUESTIONNAIRE = """Is the solution on premise? Quantity of servers for training & Primary: Cloud + edge (mobile/PC). On-prem option: supported for regulated enterprise deployments.
Is the solution on CSP? Which instance and how many for Yes: AWS (c6i.8xlarge) and GCP (Cloud Run)
Product: Dotsin"""


class V1972Regression(unittest.TestCase):
    def test_crm_many_label_styles(self):
        for t in ("Salesforce Contact: 5003aaaa6574w52", "Contact ID (CRM): 5003aaaa6574w52", "CRM - 5003aaaa6574w52",
                  "CRM Salesforce ID: 5003aaaa6574w52", "sfdc contact id 5003aaaa6574w52 please", "crm id=5003aaaa6574w52."):
            self.assertEqual(rules.scan_crm(t), "5003aaaa6574w52", t)
        self.assertEqual(rules.scan_crm("Meeting ID: 123456789012345"), "")
        self.assertEqual(rules.scan_crm("CRM review of AcmeAnalyticsPlatform notes"), "")
        self.assertEqual(rules.scan_crm("CRM opp 0065g00000XyZ12AbC and contact 0035g00000AbCdEfGh"), "0035g00000AbCdEfGh")

    def test_ai_workload_natural_phrasings(self):
        cases = {"Natural Language Processing (NLP)": "NLP", "Large Language Model": "LLM", "LLM/NLP": "LLM, NLP",
                 "Text generation": "LLM", "CV (object detection)": "CV", "Vision-Language Model": "VLM",
                 "Image classification": "CV", "Generative AI": "GenAI", "Graph Neural Network": "GNN", "BioBERT": "", "Time-series": ""}
        for raw, want in cases.items():
            self.assertEqual(rules.clean_value("ai_workload", [raw]), want, raw)
        f = run_one("transcript", "Chat assistant using an LLM and text classification.", {"ai_workload": ["Large Language Model", "Natural Language Processing"]})
        self.assertEqual(f["ai_workload"]["value"], "LLM, NLP")

    def test_na_filter_does_not_eat_real_values(self):
        for key, val in (("company_name", "Navitas Analytics"), ("product_name", "NASA Vision"), ("ai_workload", "Natural Language Processing")):
            self.assertNotEqual(rules.clean_value(key, val), "", val)
        for val in ("N/A", "NA", "n/a - not applicable", "Not provided by the customer"):
            self.assertEqual(rules.clean_value("company_name", val), "", val)

    def test_bu_fallback_for_questionnaire_only(self):
        f = run_one("questionnaire", QUESTIONNAIRE, {"bu": ""})
        self.assertEqual(f["bu"]["value"], "Cloud, Edge"); self.assertEqual(f["bu"]["bu_basis"], "deployment_inferred")
        self.assertTrue(any("model returned no BU" in a for a in f["bu"]["python_processing"]["actions"]))
        self.assertEqual(run_one("transcript", QUESTIONNAIRE, {"bu": ""})["bu"]["value"], "")      # not for free text
        self.assertEqual(run_one("questionnaire", "Is the solution on CSP? No", {"bu": ""})["bu"]["value"], "")
        self.assertEqual(run_one("questionnaire", QUESTIONNAIRE + "\nBU: Edge", {"bu": ""})["bu"]["value"], "Edge")  # explicit wins

    def test_value_proposition_split_call_and_short_warning(self):
        ex.SPLIT_NARRATIVE_CALL = True
        try:
            llm = FakeLLM(lambda d: {"value_proposition": "Short."})
            res = ex.extract_source("transcript", "Some meeting text.", "", llm, "4B")
        finally:
            ex.SPLIT_NARRATIVE_CALL = False
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("This request has ONE field", llm.calls[1][1]["content"])
        self.assertIn('"value_proposition"', llm.calls[1][1]["content"].split("FIELD GUIDE", 1)[1].split("DOCUMENT START", 1)[0])
        self.assertNotIn('"value_proposition"', llm.calls[0][1]["content"].split("FIELD GUIDE", 1)[1].split("DOCUMENT START", 1)[0])
        self.assertTrue(any("short" in a for a in res["fields"]["value_proposition"]["python_processing"]["actions"]))

    def test_value_proposition_prompt_asks_for_a_paragraph(self):
        for prof in ("4B", "7B_14B"):
            body = ex.build_messages("User Prompt", "n", "DOC", ex.LLM_FIELDS, prof, True)[1]["content"]
            self.assertIn("3 to 5 sentences", body)


class V1973Regression(unittest.TestCase):
    def test_bare_crm_id_only_in_user_prompt(self):
        up = "Company is Acme. Use 5003aaaa6574w52 for the CRM record."
        self.assertEqual(run_one("user_prompt", up, {})["crm_contact"]["value"], "5003aaaa6574w52")
        self.assertEqual(run_one("user_prompt", "Salesforce 5003aaaa6574w52", {})["crm_contact"]["value"], "5003aaaa6574w52")
        self.assertEqual(run_one("transcript", up.replace("CRM record", "meeting"), {})["crm_contact"]["value"], "5003aaaa6574w52"
                         if "CRM" in up.replace("CRM record", "meeting") else "")
        self.assertEqual(run_one("questionnaire", "Ref 5003aaaa6574w52 attached", {})["crm_contact"]["value"], "")
        self.assertEqual(run_one("user_prompt", "Meeting ID 123456789012345 and ticket INCIDENTRECORDLONG", {})["crm_contact"]["value"], "")

    def test_optional_on_prem_does_not_add_edge(self):
        self.assertEqual(rules.infer_bu_from_deployment("Is the solution on CSP? Yes: AWS\nIs the solution on premise? Optional on-prem deployment supported for regulated customers.")[0], "Cloud")
        self.assertEqual(rules.infer_bu_from_deployment("Is the solution on premise? Primary: Cloud + edge (mobile/PC). On-prem option: supported for regulated enterprise deployments.")[0], "Cloud, Edge")
        self.assertEqual(rules.infer_bu_from_deployment("Where is it deployed? Hosted on Azure. Edge devices are planned for next year.")[0], "Cloud")

    def test_short_answer_rule_has_vp_exception_and_hints_present(self):
        for prof in ("4B", "7B_14B"):
            m = ex.build_messages("Questionnaire", ex.source_notes("questionnaire", prof), "DOC", ex.LLM_FIELDS, prof, True)
            self.assertIn("EXCEPTION: Value Proposition and Use Case", m[0]["content"])
            self.assertIn("node classification", m[1]["content"])
            self.assertIn("Cloud + edge", m[1]["content"])

    def test_value_proposition_hint_when_higher_priority_is_short(self):
        long_vp = "The ISV builds a large behavioral model platform. " * 10
        up = run_one("user_prompt", "Value: faster.", {"value_proposition": "Faster inference."})
        q = run_one("questionnaire", long_vp, {"value_proposition": long_vp})
        rev = build_review({"user_prompt": {"fields": up}, "questionnaire": {"fields": q}})
        self.assertEqual(rev["value_proposition"]["preselect"], "user_prompt")   # priority rule unchanged
        self.assertIn("questionnaire", rev["value_proposition"]["hint"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
