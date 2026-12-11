# Intel TSOW Generator — V19.7.3

A Streamlit application that extracts 17 TSOW fields independently from a User Prompt, Technical Questionnaire and Meeting Transcript, compares the source candidates, supports human review, and populates the supplied editable PowerPoint template.

## 1. Requirements

- Python 3.10 or newer
- Access to an OpenAI-compatible inference endpoint (vLLM is the default)
- The server must be reachable from the machine running Streamlit

## 2. Install and run

### Windows

1. Extract the ZIP to a writable folder.
2. Open the folder and edit `.env` if the endpoint/model differs from the defaults.
3. Run `run_app.bat`.
4. Open the Streamlit URL printed in the terminal (normally `http://localhost:8501`).

### Manual setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 3. Model configuration — edit only `.env`

Default vLLM Qwen3-4B endpoint supplied for this deployment:

```env
LLM_BASE_URL=http://127.0.0.1:8100/v1
LLM_API_KEY=not-needed
LLM_MODEL=Qwen/Qwen3-4B-Instruct-2507
LLM_TEMPERATURE=0.1
LLM_MAX_OUTPUT_TOKENS=4096
LLM_CONTEXT_LENGTH=16384
LLM_TIMEOUT=300
LLM_PARALLEL_CALLS=1
```

The `LLM_MODEL` value must exactly match an ID returned by the endpoint's `/v1/models` route. Use the application's **Test model connection** button to check reachability and list available IDs.

### Other vLLM endpoints provided

Gemma 4 E4B:

```env
LLM_BASE_URL=http://127.0.0.1:9000/v1
LLM_API_KEY=not-needed
LLM_MODEL=google/gemma-4-E4B-it
LLM_CONTEXT_LENGTH=32768
```

Qwen3.5-2B:

```env
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_API_KEY=not-needed
LLM_MODEL=Qwen/Qwen3.5-2B
LLM_CONTEXT_LENGTH=32768
```

### Ollama OpenAI-compatible endpoint (optional)

Ollama is not separately integrated. The same OpenAI-compatible client can be pointed at Ollama's `/v1` API:

```env
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:7b
LLM_CONTEXT_LENGTH=32768
```

The Ollama model must already be installed and available. API features such as strict JSON schema support can vary by server/model; V19 retries with JSON-object mode if strict schema mode is rejected. `LLM_CONTEXT_LENGTH` is a client-side token-estimation guardrail; it does **not** reconfigure the server's loaded context window. The inference server administrator controls actual context capacity.

> If Streamlit is running on your laptop but vLLM/Ollama is on a remote SDP server, `127.0.0.1` points to the laptop. Use the server hostname/IP or the SDP port-forward address reachable from the Streamlit machine.

## 4. Extraction behaviour

- One complete prompt per source, with shared field definitions and source-specific instructions.
- Source documents are not combined in an LLM extraction request.
- User Prompt, Questionnaire and Transcript are processed sequentially by default (`LLM_PARALLEL_CALLS=1`).
- Source priority for initial review: User Prompt → Questionnaire → Transcript.
- Python performs deterministic normalization, evidence-text matching, source comparison and approved post-merge defaults.
- Dependencies have no defaults.
- AI Workload accepts only CV, NLP, LLM, GenAI, GNN and VLM.

## 5. PowerPoint template

The supplied `Tsow template.pptx` is installed as:

`tsow/assets/tsow_template.pptx`

The exporter locates fields by their existing table labels. If you replace the template later, keep these labels intact: Company Name, Product Name, BU, Performance Metrics, Success Criteria, Dependencies, Value Proposition, Intel, ISV, CRM, Use Case, AI Workload, Intel Software Stack, Model/s, Model Optimizations, OS, Intel Target Hardware.

V19 writes into the existing table cells and retains the template's paragraph/run formatting, cell geometry and alignment. It does not rebuild the slide or automatically shrink text. Keep the label text unchanged when editing the template.

## 6. Character limits

- Use Case: 189 characters
- Value Proposition: 1,014 characters
- Performance Metrics: 160 characters
- Success Criteria: 276 characters
- Dependencies: 140 characters

V19 flags over-limit fields in the review and export area. It does not silently truncate or automatically shorten them. Review and edit flagged values manually. PPTX export remains available with a warning so the user can decide whether to proceed.

## 7. Outputs and logs

- Editable PPTX populated from the supplied template
- Final reviewed JSON with source extraction/evidence records
- Per-run source JSON and input text files in `runs/`
- Application log in `logs/tsow_generator.log`

PDF and editable PPTX exports are included in V19.

## 8. Important limitations

- No live access to the SDP/vLLM endpoints was available during package validation. Use Test model connection on the target machine.
- The app checks textual evidence matches; this is not semantic fact verification.
- Scanned PDFs require OCR before upload.
- Character limits are hard warning thresholds supplied from manual template measurements. Actual visual fit also depends on the content and PowerPoint renderer.
- V19's PowerPoint export preserves template formatting but does not guarantee that every possible string will fit the cell; review the exported slide before sending it externally.


## V19.7.3 — current behaviour (replaces the older V19 / V19.1 / V19.6 notes)

- One extraction request per source (User Prompt, Questionnaire, Transcript). Sources never share text.
- **CRM Contact is found by Python**, not by the model: Salesforce/force.com URL, a labelled ID (`Salesforce ID:`, `SFDC ID:`, `CRM ID:` ...), or a bare Contact ID starting with `003`. It is copied exactly.
- **Performance Metrics = the metric names that appear in Success Criteria.** Success Criteria holds the targets (values, units, conditions); Performance Metrics holds only the names (for example `p95 latency`, `Accuracy`). Python enforces this per source (`METRICS_FOLLOW_SUCCESS_CRITERIA=1`), the review screen warns when the two differ, and a button syncs the names from Success Criteria.
- **BU**: an explicit Intel BU assignment wins; otherwise the model may classify from where the product is deployed, and that value is labelled `deployment_inferred`. An explicit BU in any source outranks an inferred BU when sources are compared.
- **Defaults** (Model Optimizations, Intel Software Stack only) use the selected AI Workload / Intel Target Hardware / Models values, never raw source text, and never overwrite a source value. They are shown as a "Python recommendation (not stated in any source)" with Use / Reject buttons. BU and Dependencies never get defaults.
- **Prompt size**: the prompt contains one compact field guide for the chosen profile (`4B` or `7B_14B`). `tsow/assets/instructions.txt` stays as the full 17-field reference (labels, order, owners, sections). `FIELD_GUIDE_MODE=full|both` puts the long reference into the prompt (needs a large context window).
- **V19.7.3 fixes**: a standalone CRM ID typed in the User Prompt is accepted without a label (other sources still need a CRM/Salesforce label); questionnaire BU inference ignores optional / alternative / planned deployments; the system prompt's short-answer rule no longer applies to Value Proposition and Use Case; the BU and AI Workload prompts have clearer hints (`Cloud + edge` = Cloud, Edge; node classification = GNN; intent classification = NLP); when the selected Value Proposition is under 200 characters and another source has a much fuller one, the review screen shows a hint (selection order is unchanged).
- **V19.7.2 fixes**: CRM scan accepts any wording near a CRM/Salesforce/SFDC/Contact ID label (for example `Salesforce Contact: ...`); AI Workload maps natural phrasings (`Large Language Model`, `Natural Language Processing (NLP)`, `LLM/NLP`, `Text generation`) to the six categories; a bug that emptied any value starting with `Na` (for example `Natural Language Processing`, `Navitas`) is fixed; BU for a questionnaire is inferred by Python from the deployment answers when the model returns none (`BU_PYTHON_FALLBACK=1`, labelled inferred; explicit BU still wins); Value Proposition prompt asks for a 3-5 sentence paragraph and `SPLIT_NARRATIVE_CALL=1` gives it its own model call (on for the 4B zip, off for the 7B/14B zip).
- **V19.7.1 fixes**: Performance Metrics now follows the Success Criteria source even when a higher-priority source has metrics but no criteria; conflicting explicit BU statements in one source leave BU empty (the model's answer is not used as a fallback); the 7B_14B prompt includes four short fictional format examples (Performance Metrics, Success Criteria, AI Workload, Dependencies), the 4B prompt includes none.
- **Provenance**: the final JSON includes, per field, the origin (source / combined / python_default / manual_edit), raw model value, cleaned value, evidence, evidence status and the Python actions.

### Settings (.env)
`EXTRACTION_PROFILE=4B | 7B_14B` · `FIELD_GUIDE_MODE=profile | full | both` · `METRICS_FOLLOW_SUCCESS_CRITERIA=1` · `DEFAULTS_PREFILL=1`

### Tests
`python -m unittest tests.test_v19_7` (40 tests). They use a fake model, so they check the Python rules, prompt assembly and source isolation only. They are not live Qwen/Gemma inference tests.
