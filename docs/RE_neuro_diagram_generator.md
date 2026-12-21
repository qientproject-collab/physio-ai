# RE: medicalillustration.app Neurology Diagram Generator

> Reverse-engineering prep doc — target: `https://medicalillustration.app/de/tools/neurology-diagram-generator`
> Method: static JS bundle analysis (REA `analyze_javascript_application` + manual chunk mining). No execution.

## 1. What it is

A Next.js (App Router, i18n: de/en/es/ja/ko/zh/fr) marketing+tool page. The tool is a **thin client** over a
backend task API that wraps **OpenAI image models**. User types a diagram description → submit → poll → image.
This is the pattern to copy for physio-ai's "generate an explainer diagram" feature.

## 2. Core architecture (from `page-f428c70a81895974.js`)

### 2.1 Generation flow
```
user prompt (o = trimmed textarea)
  -> POST /api/task/create
       body: { model: "gpt-image-2",
               input: { prompt, aspect_ratio, resolution: A.toUpperCase(), nsfw_checker: false } }
  -> response: { code, data: { taskId }, ... }
  -> poll: GET /api/task/query?taskId=<id>
       -> { code, data: { status, imageUrls / resultUrls, successFlag, error } }
       -> status in [SUCCESS, COMPLETED] => show imageUrls[0]
       -> status in [GENERATE_FAILED, FAILED, FAIL, ERROR] or successFlag==2 => error
```

### 2.2 Request payload shape (exact)
```json
{ "model": "gpt-image-2",
  "input": { "prompt": "...", "aspect_ratio": "...", "resolution": "HD|...", "nsfw_checker": false } }
```
- `aspect_ratio` is a UI-selected value (dropdown).
- `resolution` is uppercased client-side before send.
- `nsfw_checker` hardcoded `false`.

### 2.3 Model
- Send body uses `model: "gpt-image-2"`.
- Credit lookup key uses `gpt-image-2.5` via `g.S_("gpt-image-2.5", A)` — pricing/credits are **model+resolution keyed**.
- Both are OpenAI image models; backend resolves the actual `resolved_model`.

### 2.4 Credits / gating
- `B.credits.left_credits` vs required `Z` (from the model/resolution pricing fn).
- `left < required` → show "not enough credits" modal, block.
- `code === -1` from API → sign-in required.
- `code === -3` → some credit/account edge (data has a number).

### 2.5 Progress UX
- Local fake progress bar driven by `setInterval`: eases 0→100 over an estimated duration while polling.
- Cancellation via a monotonic task id (`K.current`) — stale poll results are dropped.

## 3. Full API surface (all chunks)

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/task/create` | POST | start image task (body above) |
| `/api/task/query?taskId=` | GET | poll task status/result |
| `/api/download?url=` | GET | proxy/download result image |
| `/api/checkout` | POST | payment |
| `/api/pricing?locale=` | GET | price list |
| `/api/get-user-info` | GET | user + credits |
| `/api/add-feedback` | POST | feedback |
| `/api/update-invite` | POST | invite/referral |
| `/api/events` | POST | analytics events |

## 4. i18n / prompt engineering

- All UI strings via `Y(key)` = `o.c3("tools")` (i18n namespace `tools`).
- Example prompts: a client-side array `k` of `{ prompt }` objects; a button picks a random one and injects into textarea.
- The DE page exposes 6 worked examples (Neuronaler Signalweg, Kortikale Schichten, Funktionelle Gehirnregionen,
  Rückenmarksbahnen, Neuromuskuläre Endplatte, Autonomer Reflexbogen). Each is a dense, exam-ready teaching figure.

### 4.1 The prompt recipe they recommend (their "Tipps")
A good diagram prompt defines, in order:
1. **View/plane** — sagittal / coronal / axial / cross-section
2. **Exact structures** — tracts, nuclei, vascular territories to label
3. **Lateralization** — left / right / bilateral
4. **Clinical landmark / level** — e.g. L3-L4 for lumbar puncture
5. **Detail tier** — simplified teaching figure vs detailed specialist plate
6. **Lesion location, conduction direction, symptom correlation** (if clinical)

## 5. Reusable patterns for physio-ai

| Pattern | How to reuse in physio-ai |
|---|---|
| Async task + poll | Any long LLM/image job: submit → `taskId` → poll. Avoid blocking the browser. |
| `model + input{prompt,aspect_ratio,resolution}` | Keep generation params model-agnostic; swap `gpt-image-*` for whatever the backend resolves. |
| Credit gate before submit | Check budget/credits client-side, block with modal instead of mid-flight failure. |
| Monotonic task-id cancellation | Discard stale polls; prevents "old image flashes then new one" races. |
| Fake progress bar over poll | Smooth UX without server stream support. |
| Random example prompts | Ship physio-specific prompt templates (see §6) as the "try an example" affordance. |
| 6-part prompt recipe | Turn into a physio prompt builder: plane + structure + side + level + detail + symptom. |

## 6. Physio-specific prompt template (start)

```
A clean clinical teaching diagram of <REGION>, <VIEW> (sagittal/coronal/axial/cross-section),
lateralized <LEFT/RIGHT/BILATERAL>. Label: <structures/tracks/landmarks>.
Show <lesion/deficit> at <level>, conduction <direction>, with symptom correlation <...>.
Detail tier: <simplified patient-education figure | specialist plate>.
```
Examples to seed:
- Lumbar plexus L2-L4, cross-section, L3-L4 landmark, simplified patient figure.
- Brachial plexus, coronal, with dermatome overlay.
- Peroneal nerve, lateral view, common fibular lesion site at fibular head.

## 7. Verification limits (be honest)
- Static analysis only — REA did not execute the app. Runtime API contract (exact `data` fields,
  `successFlag` semantics, error codes) is inferred from the poll handler, not observed on the wire.
- `nsfw_checker:false` is a client flag; backend may still enforce.
- 27 of 28 inventoried chunks were outside `source_paths` scope for the deep analysis; the
  endpoint list is from a full-chunk grep, the flow detail from the page chunk only.

## 8. Artifacts
- Bundles: `~/.hermes/cache/scratch/medillus-js/` (28 chunks, 28/28 downloaded)
- HTML snapshot: `~/.hermes/cache/scratch/neuro.html`
- Page chunk (flow): `page-f428c70a81895974.js`
