# Course Project Report

> **DRAFT NOTES – to be deleted**
>
> Below a generated draft structure for the report (on which will be based
> the Canva presentation)

## Taiwan International Student Healthcare and Administrative Document Explainer

| Report information | Details |
| --- | --- |
| Course | M0008 Introduction to Artificial Intelligence |
| Assignment | Course Project – Final Presentation |
| Project | Taiwan Healthcare and Admin Explainer |
| Group | 1 |
| Authors | 415856136 Jonathan Cheng (鄭崇理)<br>415853034 Juan Ogayar Sena (歐陽弘毅)<br>412855180 Raymundus Deaven Goana (吳得豐)<br>415853059 Hantzler Geoffrey (韓哲睿)<br>415853091 Rabjeet Singh (辛拉傑)<br>415853075 Rahul (辛睿豪)<br>415853083 Chinglen (清連山) |
| Instructor | Chen Duen Kai (陳惇凱) |
| Submission date | December 20, 2026 |
| Version / status | v3 — final submission, some items pending |

> **Draft notice:** This document combines implementation details found in the
> repository with a proposed evaluation plan. Bracketed items, empty tables,
> illustrative examples, and planned methods are not evidence of completed
> experiments. Replace them with verified information before submission.

## Abstract

International students in Taiwan may find official healthcare and
administrative information difficult to locate and understand. This project
developed a question-answering application that retrieves passages from
official sources and uses a language model to generate explanations. Its
evaluated Ingestor Mode combines multilingual BGE-M3 embeddings, Qdrant, and
Gemini; a separate Files Mode supports local PDFs. The design uses managed
services and free tiers, although indexing the corpus took more than 10 days.
In a 50-question evaluation, the application scored 48.75% on questions
labeled answerable, compared with a provisional 76.25% for Gemini prompted
directly. It achieved a mean insufficient-information handling score of 95%
on the 10 questions labeled out of scope. A separate RAGAS assessment of
re-retrieved passages indicated opportunities to improve retrieval. The small
test set, unconfirmed baseline settings, and lack of a user study limit the
conclusions. Future work includes expanding and refreshing sources and
improving the evaluation.

**Keywords:** retrieval-augmented generation; Taiwan; international students;
administrative information; healthcare information; document question answering.

## 1. Introduction

International students in Taiwan may need to understand official information
about healthcare, National Health Insurance (NHI), residency, and other
administrative procedures. This information is often lengthy, formal, and
spread across multiple documents and websites. Language barriers and cultural
distance can make it harder to understand, and may also make healthcare
consultations less effective. This project explores whether a natural-language
question-answering interface can make such material easier to understand and
explore, while giving users the sources to verify it.

The project was conceived from the start to cover both healthcare and
administrative information for international students in Taiwan. The
preliminary presentation emphasized healthcare, and some early materials did
not state this dual scope clearly; the objective itself was unchanged. Answer
accuracy and user comprehension were identified as important measures of
success.

The resulting prototype uses retrieval-augmented generation (RAG) [1]: it retrieves
document passages relevant to a question and supplies them to a language model
to help generate an answer. It offers two retrieval paths: Files Mode for local
PDFs and Ingestor Mode for previously crawled records indexed by a separate
Ingestor. The project brings these sources into a shared question-answering
interface and provides source information for users to examine. Answers and
sources still require verification; the system does not replace official
guidance or professional advice. Answer quality was evaluated using a
50-question test set; user comprehension remains to be evaluated.

**Team contributions**

| Team member | Main contribution | Supporting contributions |
| --- | --- | --- |
| 415856136 Jonathan Cheng (鄭崇理) | App development and deployment; report meta-structure | Architecture sections of the report; presentation review |
| 412855180 Raymundus Deaven Goana (吳得豐) | Data collection | Introduction, motivation, and data sections of the report; general reviews |
| 415853034 Juan Ogayar Sena (歐陽弘毅) | Testing | Evaluation methodology and results sections of the report; presentation review |
| 415853083 Chinglen (清連山) | Testing | Results and conclusion sections of the report; presentation review |
| 415853059 Hantzler Geoffrey (韓哲睿) | Testing | References and general review of project deliverables |
| 415853075 Rahul (辛睿豪) | Testing | References and general review of project deliverables |
| 415853091 Rabjeet Singh (辛拉傑) | Testing | References and general review of project deliverables |

## 2. Motivation and Objectives

### 2.1 Problem and intended users

The intended users are international students in Taiwan who are adapting to a
new healthcare system and administrative environment. Official sources, such
as laws, regulations, and agency pages, are written to be authoritative, so
they can be long, formal, and difficult to read. A student who must locate and
interpret the relevant passage in a lengthy document, possibly in an unfamiliar
language, faces a considerable burden. The project's preliminary presentation
illustrated this with a long National Health Insurance Act page from the
national laws and regulations database.

A concrete example from the team's own search illustrates the problem. The
question was whether dental scaling and a simple extraction can be claimed in
the same visit under NHI. A general web search returned a generated English
overview that cited the NHI administration website (Figure 1). The underlying
rules, however, are in the official NHI medical service payment standard for
dentistry, a 17-page Traditional Chinese PDF made up of dense tables of
procedure codes, conditions, and revision markings (Figure 2). Locating and
interpreting the relevant entry in such a document requires reading Chinese and
understanding how the payment tables are organized. (The generated overview was
not checked for accuracy; the example is meant only to show the access
barrier.)

![Google search result with a generated overview for an NHI dental billing question](miscellaneous/motivation_google_search.png)

*Figure 1. Example web search for an NHI dental billing question. The generated
overview cites the NHI administration website.*

![First page of the NHI medical service payment standard for dentistry](miscellaneous/motivation_nhi_payment_standard.png)

*Figure 2. First page of the official NHI medical service payment standard for
dentistry (Part 3), a Traditional Chinese PDF of 17 pages with dense tables.*

The project is therefore motivated by understanding as well as retrieval: users
should be able to ask a question in natural language and receive an
explanation connected to the source documents, so that they can inspect the
supporting material. The scope covers healthcare, NHI, and other administrative
procedures. The system is an information aid, not a substitute for an official
decision, professional advice, or a user's own source verification.

### 2.2 Why use an LLM and RAG?

A large language model (LLM) is a deep-learning model for natural language
processing, which places it at the intersection of natural language processing,
machine learning, and deep learning within artificial intelligence [2]. An LLM
can restate and explain text in natural language, which is useful when official
wording is difficult to understand. An LLM alone, however, answers from its
prior knowledge, which may be outdated or unrelated to the user's specific
official sources.

Retrieval-augmented generation (RAG) [1] addresses part of this problem. In a
simple RAG pipeline, source documents are split into chunks and converted to
embeddings stored in a vector database; for a question, the most relevant
chunks are retrieved and passed to an LLM, which generates the response [3].
An embedding is a numerical representation of text that lets the system
compare passages by similarity; a vector database stores and searches these
representations [4].
The model can thus be asked to answer from selected sources, and the system can
show which documents were used, supporting verification. Retrieval does not
guarantee that the selected passages are correct or complete, nor that the
model will use them faithfully; these are evaluated in Section 6.

The preliminary presentation highlighted two further reasons for using this
approach. The first is *flexibility*: the same pipeline can answer questions
across healthcare and administrative topics, and new sources can be added by
indexing them rather than by writing rules for each question. The second is
*ease of use*: users can ask in ordinary language instead of navigating
websites and keyword searches. These are intended benefits that the evaluation
has yet to test.

The project also used managed, free-tier services where practical, which shaped
the choice of a hosted language model and vector database (see Section 4.4).

### 2.3 Objectives and requirements

The project has five objectives. Each is linked to the evaluation method that
assesses it (Section 6) and the section that reports the outcome (Section 7).

| Objective / requirement | How it is assessed | Method / results |
| --- | --- | --- |
| Provide answers grounded in indexed sources | Answer correctness and grounding review | 6.2 / 7.1 |
| Help users find supporting sources | Citation presence, validity, relevance, and support | 6.3 / 7.2 |
| Support understanding of official information | Comprehension questions, if a user study is feasible | 6.4 / 7.3 |
| Provide a usable question-answering interface | Task observations and, if feasible, SUS | 6.4 / 7.3 |
| Operate within project resource constraints | Document configuration, quota observations, and cost estimates | 4.4 / 7.4 (if completed) |

The preliminary presentation identified accuracy and user comprehension as
success metrics. For the final evaluation, comprehension is treated as distinct
from interface usability and task completion time.

> **PENDING:** Before submission, check that every objective above has a
> completed method (Section 6) and reported result (Section 7), and that the
> evaluation workbook (`tests/user_flow/TKU_M0008_RAG_Evaluation_Suite.xlsx`)
> covers each of them.

## 3. Data and Methodology

### 3.1 Source selection and collection

The corpus is a simple, best-effort collection of public pages and documents
from Taiwanese official health and legal websites, gathered with a custom
crawler [5]. The source configuration is listed in Appendix A. The initial
scope of websites was wider, but the team reduced it once this list was judged
sufficient. Public availability alone does not establish that every form of
reuse is permitted; the team did not review the terms of use of each site.

| Group | Hosts | How it was used |
| --- | --- | --- |
| Approved hosts | `www.mohw.gov.tw`, `mohw.gov.tw`, `dep.mohw.gov.tw`, `www.nhi.gov.tw`, `nhi.gov.tw`, `data.nhi.gov.tw`, `mohwlaw.mohw.gov.tw` | Crawled to depth 2 from the seed pages for the Ministry of Health and Welfare (MOHW), the National Health Insurance Administration (NHI) and MOHW's legal database |
| Leaf host | `law.moj.gov.tw` (Laws & Regulations Database) | Linked laws are collected but not crawled further; a link to one extends the crawl to depth 3 |
| File host | `media.nhi.gov.tw` | NHI attachments (PDF files) |

Collection took place around November 28. Some NHI pages could not be crawled:
the crawler received HTTP rejections (for example from Cloudflare protection)
even though the sites' robots.txt files permitted crawling in principle. The
important NHI documents were therefore collected directly from their attachment
URLs instead. The
configuration also lists a set of directly specified laws, regulations and
attachments, plus eight unverified candidate laws that are excluded by default.

The scraper applied a few simple rules:

- **Language:** only the Chinese-language pages were kept; the English versions
  were skipped to reduce the corpus size. BGE-M3 [6] is multilingual, so English
  questions can still match Chinese passages.
- **Size limits:** a maximum of 200,000 characters per document and 30 MB per
  file, chosen to avoid collecting more than needed.
- **Deduplication:** duplicate documents were removed.
- **Not done:** no further cleaning or topic filtering, and no refresh
  schedule, so it may not reflect later changes to the official sources.

### 3.2 Source preparation and indexing

The application provides two retrieval paths. JSONL (JSON Lines) stores
structured data as one JSON value per line [7].

| | Files Mode | Ingestor Mode |
| --- | --- | --- |
| Input | Local PDF files | Previously crawled JSONL records |
| Preparation | Extract PDF pages and split text into chunks | Validate and split selected records in the separate Ingestor |
| Document embeddings | Google Gemini embedding model | BGE-M3, generated by the Ingestor |
| Storage | Qdrant PDF collection | Separate Qdrant BGE-M3 collection |
| Query embeddings | Google Gemini embedding model | BGE-M3, using a local or configured remote backend |

For PDF indexing, the code uses a recursive text splitter configured with
1,000-character chunks and 200-character overlap. For crawled records, chunk
size and overlap are configurable in the Ingestor; unverified candidate
records are excluded by default. The Ingestor supports a local JSONL file or a
Google Cloud Storage object and stores a local resume checkpoint.

For the evaluated crawl, the Ingestor selected 17,253 valid records. The
Ingestor Mode collection holds 315,953 points, matching the estimated chunk
count. Files Mode is a secondary showcase of the PDF path; the evaluation in
this report uses Ingestor Mode. Appendix A gives the record breakdown,
collection details and checkpoint observation.

### 3.3 Question-answering procedure

After the selected retrieval resources are initialized, a submitted question
is embedded with the model corresponding to that retrieval path. The current
RAG implementation searches the selected Qdrant collection for up to four
similar chunks, formats the retrieved text with available source metadata,
and sends the context and question to Gemini. The response is streamed to the
chat interface. The prompt instructs the model to use the supplied context,
cite sources, and say when the information is not present; these instructions
are not a guarantee of correct grounding or citation.

Although previous messages remain visible in the chat interface, the current
implementation embeds only the latest question for retrieval and does not
include earlier conversation turns in the Gemini prompt. The retrieved
document passages are included as context; prior chat history is not.

![User flow from retrieval initialization to a streamed answer](user_flows.png)

*Figure 3. User flow and the two index-preparation paths. Editable source:
[user-flows.md](user-flows.md).*

The evaluation used Ingestor Mode, BGE-M3 embeddings and Gemini, retrieving up
to four passages by cosine similarity [8]. The complete configuration and
prompt are recorded in Appendix C.

### 3.4 Observation: Ingestor slowness

Indexing the crawled corpus was by far the slowest step of the project. The
Ingestor estimated about 316,000 chunks. Early in the run (Figure 4), after
5 h 37 min it had embedded about 6,000 chunks, roughly 0.3 chunks per second,
and projected another 11 days to finish. In total, indexing took the team more
than 10 days across resumed runs. The local resume checkpoint allowed the job
to continue after interruptions: the final run (Figure 5) reports 72,362 chunks
embedded and uploaded in 1 day 16 h, with 14,075 records skipped (mostly records
already processed in earlier runs).

![Ingestor progress early in indexing, with an estimated 11 days remaining](miscellaneous/ingestor_slowness_snapshot_ongoing.png)

*Figure 4. Ingestor progress early in indexing: 20,078 of 315,953 chunks
counted as processed (including previously completed records), 6,035 chunks
newly embedded in 5 h 37 min, and an estimated 11 days remaining.*

![Ingestor completion summary for the final run](miscellaneous/ingestor_slowness_snapshot_end.jpg)

*Figure 5. Ingestor completion summary of the final run: 3,186 records
indexed, 14,075 skipped, and 72,362 chunks upserted into the collection in
1 day 16 h.*

This duration was the main reason the team did not try to expand or change the
dataset once indexing was underway. The cause of the slowness was not
investigated. The following are untested hypotheses based on how the code is
written:

- **CPU embedding.** The Ingestor loads BGE-M3, a large multilingual
  model, in the Ingestor process in full precision (`use_fp16=False`) and
  sets no device. Without a GPU, embedding about 316,000 chunks of up to
  1,000 characters would be slow.
- **Small sequential batches.** Chunks are embedded in batches of 8, and the
  Ingestor alternates between embedding and uploading, so neither step overlaps
  with the other. The Modal service used for remote embedding likewise accepts
  at most 8 texts per request and runs on 4 CPU cores without a GPU.
- **Upload latency.** Each upload of 64 points waits for the cloud Qdrant
  cluster to confirm. The cluster is hosted in an AWS Asia-Pacific (Seoul)
  region, which may be far from the machine running the job.
- **Corpus size and redundancy.** The crawl was not cleaned beyond duplicate
  removal, so repeated page furniture and near-duplicate pages may have
  inflated the number of chunks.

## 4. System Architecture and Design Decisions

### 4.1 Functional integration

The application consists of the user-facing Streamlit app and a separate
Ingestor. Qdrant stores indexed vectors and document metadata. Gemini provides
chat generation. Embeddings come from one of two alternative services: Modal
(BGE-M3, Ingestor Mode) or the Gemini Embedding API (Files Mode). The Ingestor
embeds documents with a local BGE-M3 model; Modal is used only for queries.
Documentation for these technologies is listed in reference [9]; the BGE-M3
research paper is listed in reference [6]. The application also uses
LangChain components [10] to construct prompts and integrate models and
retrieval services.

![High-level functional integration of the user, app, ingestor, and services](functional-integration.png)

*Figure 6. Simplified functional integration. The remote embeddings box groups
Modal (BGE-M3) and the Gemini Embedding API as alternatives, one per mode;
Gemini Chat is the generation model. Editable source:
[functional-integration.md](functional-integration.md).*

![High-level architecture showing Files Mode and Ingestor Mode](high_level_architecture.png)

*Figure 7. High-level architecture and the two retrieval paths. Editable source:
[high-level-architecture.md](high-level-architecture.md).*

### 4.2 Key components

| Component | Role | Supporting implementation |
| --- | --- | --- |
| Streamlit app | Configuration, retrieval initialization, chat, and optional diagnostics | [app.py](../app.py), [ui.py](../src/ui.py), [sidebar.py](../src/sidebar.py) |
| Ingestor | Reads previously crawled JSONL, embeds chunks, and uploads them | [ingestion/processor.py](../ingestion/processor.py) |
| Qdrant | Stores and searches vector collections and payloads | [retrieval/collections.py](../src/retrieval/collections.py) |
| Retrieval orchestrator | Decides which retrieval path to build (Files Mode or Ingestor Mode), asks the user to confirm initialization, checks the selected Qdrant collection, resets the chat if the index changes, and returns the ready RAG system | [retrieval/controller.py](../src/retrieval/controller.py) |
| Gemini | Chat generation, and PDF and query embeddings for Files Mode | [retrieval/factory.py](../src/retrieval/factory.py), [retrieval/gemini_pdf.py](../src/retrieval/gemini_pdf.py) |
| BGE-M3 | Local BGE-M3 embeds crawled documents in the Ingestor; queries can use a local model or the remote Modal endpoint | [retrieval/bge.py](../src/retrieval/bge.py) |
| Modal endpoint (optional) | Remote service that serves BGE-M3 query embeddings | [services/modal_bge/modal_bge.py](../services/modal_bge/modal_bge.py) |

The Streamlit resource cache [9] can reuse compatible resources within an app
process. Initialization confirmation is scoped to a browser ID stored in
`localStorage` and a retrieval configuration; confirmation records are held
in server process memory. This enables refresh and cross-tab confirmation for
the same browser while the relevant process remains available. It is not
authentication, shared cross-process storage, or a guarantee of persistence
across server restarts.

### 4.3 Network integrations

The following diagrams show the shared app connection and the network paths
specific to each retrieval mode. Files Mode and Ingestor Mode are alternatives;
only the selected mode is used for a question.

![Shared browser, Streamlit app, cache, and Gemini chat connections](network_shared.png)

*Figure 8. Shared app connection. Editable source:
[network-architecture.md](network-architecture.md).*

![Files Mode connections to local PDFs, Gemini embeddings, and Qdrant](network_files_mode.png)

*Figure 9. Files Mode network integrations. Editable source:
[network-architecture.md](network-architecture.md).*

![Ingestor Mode connections to BGE-M3, Qdrant, and optional external services](network_ingestor_mode.png)

*Figure 10. Ingestor Mode network integrations, including alternative local and
remote query-embedding backends. Editable source:
[network-architecture.md](network-architecture.md).*

### 4.4 Design decisions and trade-offs

The table records the main decisions and the reasons behind them.

| Decision | Rationale | Trade-off / question to discuss |
| --- | --- | --- |
| Free-tier or low-cost services | The team had no budget. Modal and Google Cloud stayed within their free tiers. | Quotas, availability, and potential costs |
| Qdrant vector storage | Qdrant offers a free-tier cluster (Seoul, 1 node, 0.5 vCPU, 1 GiB RAM, 4 GiB disk). It stores vectors with payloads, searches by cosine similarity, and serves both modes. | Small free cluster in a single region; hosted service dependency and collection limits |
| Gemini chat and PDF embeddings | Familiarity with Gemini and Google Cloud. The free chat quota of Gemini 4 Hydrogen was too low, so the team downgraded to gemini-3.5-flash-lite. | Lower-tier chat model for quota reasons; API quotas, usage costs, and external data processing |
| BGE-M3 for crawled records | The team first used ChromaDB, another database for storing and searching embeddings [11], then found that Qdrant with Modal and BGE-M3 worked better; the main reason was the free tier. BGE-M3 is also multilingual, so English questions can match Chinese passages, and it handles long inputs (8,192 tokens in the Ingestor). No formal model comparison was run. | Model resource needs and embedding compatibility |
| Local or remote BGE-M3 queries | Deployment flexibility | Local compute versus remote latency and dependency |
| Browser-scoped initialization confirmation | Before caching was added, every app load re-ran retrieval initialization and reprocessed the Gemini embeddings, consuming the free tier. Initialization now needs an explicit confirmation, remembered per browser across refreshes and tabs. | Process-local state and user interaction overhead |

Provider pricing and quota documentation is listed in reference [12]. Gemini
API prices may be quoted in US dollars per million tokens, with different
rates for input and output; other services use different pricing units.
Pricing and free-tier quotas are distinct, and the project's effective
limits, especially for ingress and egress, were not established or measured.
Determining them would need analysis under production load (see Sections 7.4
and 8.2).

## 5. Application Demonstration

This section walks through a typical user journey in the deployed application (<https://tku-m0008-course-project.streamlit.app>), captured on December 18, 2026. The screenshots illustrate how the interface is used; they do not establish overall system accuracy (Section 7).

1. Open the sidebar, select the retrieval index and collection, and click Initialize retrieval (Figure 11).
2. Submit a question about the indexed official sources and read the streamed answer with its file and page citations (Figure 12).
3. Ask a question the indexed material does not cover; the app says so instead of guessing (Figure 13).

![Screenshot of the sidebar before initialization](../tests/user_flow/tutorial_initialize.png)

*Figure 11. Retrieval selection and initialization. The sidebar shows the retrieval index (Crawled records · BGE-M3, remote), the collection tku_admin_scraped_bge_m3_v1, the chat model (Gemini 3.5 Flash Lite), and the Initialize retrieval button. The main panel notes that no query is embedded until a question is submitted. Captured December 18, 2026.*

![Screenshot of a question and a cited answer](../tests/user_flow/tutorial_QA.png)

*Figure 12. A question and its streamed answer. Each statement ends with the source file name and page number, and the answer continues below the visible area. Captured December 18, 2026.*

![Screenshot of an insufficient-information reply](../tests/user_flow/tutorial_QA_no_info_case.png)

*Figure 13. End of the previous answer, followed by a question that the indexed documents do not cover. The app replies that the provided documents do not contain the information. Captured December 18, 2026.*

| Demonstration item | Content |
| --- | --- |
| Question and selected retrieval mode | Q1: "Which medical items or cosmetic procedures are explicitly excluded from NHI coverage?" Q2: "Can a hospital in Taiwan refuse to treat an emergency patient if the patient cannot pay right away or is not yet enrolled?" Both were asked in Ingestor Mode (Crawled records · BGE-M3 remote, collection tku_admin_scraped_bge_m3_v1, Gemini 3.5 Flash Lite). |
| Source used and access date | Q1 cites two PDFs from the crawled collection: dl-51939-22c20553daad430ea05c073d00b44b53-3.pdf (page 58) and (檔案下載)全民健保第二期規劃報告(上)電子書.pdf (page 290). Captured December 18, 2026. |
| What the answer shows | Q1: a list of services excluded because other laws or government budgets cover them, each with a file and page citation. Q2: the app states that the provided documents contain no information on the question. |
| Important caveat | These are single illustrative cases, not evidence of accuracy. The Q2 reply means the retrieved passages did not cover the question, not that no rule exists. |

## 6. Evaluation Methodology

The evaluation was run on the Ingestor Mode configuration described in Section
3.3, using a 50-question workbook. Sections 6.1 and 6.2 describe what was run.
Section 6.3 includes 20 logged latency trials; the user study (6.4) was
prepared as a template but has not been run.

> **PENDING:** Confirm with the team whether the user study will be completed
> before submission. If not, keep it as future work (Section 8.2).

### 6.1 Research questions and test set

Research questions:

1. How often are answers correct, and how often does the system
   appropriately decline when the corpus does not support an answer?
2. How does the RAG system compare with answers obtained by prompting Gemini
   directly, without the app's retrieved documents?
3. Does retrieval return relevant context, and are the claims in the answers
   supported by it?
4. How do source information and latency behave, and what can be learned
   about quota handling? (Source-field entries and backend timings were
   recorded; no answer-level citation audit or quota stress test was
   performed.)
5. Can users understand the information and complete tasks with the
   interface? (not yet measured)

The test set has 50 English questions: 40 labeled answerable and 10 labeled
out of scope. These labels have not all been checked against the indexed
snapshot. Most indexed sources are in Traditional Chinese, so the set also
tests cross-language retrieval. The questions were drafted with a Gemini
chat assistant from the list of verified sources (11 statutes on
law.moj.gov.tw), not from the crawled text. Each answerable question has a
reference answer and an expected-source tag, such as a statute and article
number. The 10 questions labeled out of scope include visa overstay penalties,
tax, and rental law. The absence of these topics from the corpus has not been
independently verified; excluding a candidate document alone does not establish
that its information is absent from every indexed source. Because the verified
sources are healthcare laws, the set does not test administrative documents
such as residence-certificate or work-permit procedures; this is a limitation.

| Test-set characteristic | Planned / actual |
| --- | --- |
| Total questions and topic breakdown | 50: NHI rules 15, patient rights and pharmacy 9, hospitals and billing 8, autonomy, hospice and cancer 8, out-of-scope 10 |
| Languages and answerability categories | All questions in English; 40 labeled answerable, 10 labeled out of scope (expected refusal) |
| Source snapshot / collection version | Qdrant collection tku_admin_scraped_bge_m3_v1 (315,953 points); run on December 18, 2026 |
| Creation and independent review procedure | Drafted with a Gemini chat assistant; [PENDING: confirm who reviewed the reference answers and whether they were checked against the crawled snapshot] |
| Held-out / development split | None; the settings were not tuned on this set (Section 3.3) |

### 6.2 RAG quality and baseline

The app was run with Debug Mode on. The workbook records each question,
answer, source or citation field, and timing lines. The chunk text was filled
in later by repeating only the retrieval step (same query embedding, top-4
Qdrant search, and context formatting as the app); Gemini was not called again,
and the recorded answers were not changed. RAGAS was then run separately,
using the recorded answers and the re-retrieved chunks. Those chunks may differ
from the original context supplied to Gemini, so the scores cannot
conclusively establish whether the original answers were faithful to that
context.

The no-RAG baseline consists of answers obtained by prompting Gemini directly,
without the app's retrieved chunks. The model, prompt, and use of external
search have not been confirmed for every question.
Answers were
scored manually against the reference answer. RAGAS [13] (version 0.4.4) scored the RAG answers
automatically with a Gemini judge model at temperature 0. A no-retrieval
baseline has no retrieved context, so RAGAS scores are not compared across the
two systems.

| Measure | Definition / scoring rule | Applicable systems |
| --- | --- | --- |
| Answer correctness | Answerable questions only. 1 = fully correct, 0.5 = partially correct, 0 = wrong or unsupported, compared with the reference answer; scored manually | RAG and no-RAG baseline |
| Insufficient-information handling score | Out-of-scope questions only. The workbook uses 1 for a refusal and 0 for an answer, with Q43 scored 0.5 for a partial safety refusal | RAG and no-RAG baseline |
| Overall score | Mean of the scores of all 50 questions | RAG and no-RAG baseline |
| Context precision | RAGAS context precision with reference [14]: whether relevant document passages are ranked first among the 4 later re-retrieved, judged against the reference answer (0 to 1); answerable questions only. This measures retrieved document context, not chat history | RAG |
| Faithfulness | RAGAS faithfulness [14]: share of the claims in the answer judged supported by the later re-retrieved chunks (0 to 1); answerable questions only | RAG |
| Source-field presence | Count nonempty `RAG_Citations` entries other than N/A; entries can contain retrieved sources rather than answer citations (Section 6.3) | RAG |

> **PENDING:** Confirm the raters and how disagreements were resolved, the
> number of runs, the baseline model, prompt, settings and use of web search, and the RAGAS
> judge model (the script default is gemini-3.8-flash). The merged workbook
> contains baseline answers and scores for all 50 questions.
> A base model may know an answer that is absent from the corpus, so score
> factual correctness separately from compliance with the source-grounding
> instruction. Confirm the full baseline responses for Q32, Q37 and Q38;
> their provisional scores reflect only the text recorded in the workbook.

The spot-checks below refer to the re-retrieved chunks and should not be read
as verification of the original context.

| ID | Manual Score | RAGAS Faithfulness | RAGAS Context Precision | Manual Spot-Check Verdict |
| --- | --- | --- | --- | --- |
| Q01 | 0.5 | 1.000 | 0.250 | Agrees. Relevant 6-month rule is buried among general annual reports (low precision 0.25); answer stays strictly faithful to what was retrieved (1.0). |
| Q04 | 1.0 | 1.000 | 0.500 | Agrees. Answer accurately explains the Dec 23, 2024 abolition of NHI suspension and matches retrieved text (1.0); relevant chunk ranked mid-list (0.5). |
| Q07 | 0.0 | 1.000 | 0.000 | Agrees. No relevant chunks were identified (0.0); one re-retrieved PDF (2018 Taiwan Health and Welfare Report.pdf) had garbled font encoding. The answer says the information is unavailable, illustrating why high faithfulness need not mean a useful answer. |
| Q28 | 1.0 | 1.000 | 1.000 | Agrees. Retrieved the exact Medical Care Act (L0020021) confidentiality clause at rank 1 (1.0) and answered completely and faithfully (1.0). |
| Q34 | 1.0 | 1.000 | 0.917 | Agrees. The first re-retrieved chunk is an MOHW document describing the five conditions, rather than the Act itself; the answer lists all five. |

### 6.3 Reliability, citations, and performance

Source-field presence counts populated `RAG_Citations` cells for answerable
questions. Some list retrieved sources not cited in the answer, so this is not
an answer-level citation audit. For latency, the 20-trial log sums backend
debug timings: embedding plus search plus either time to the first Gemini
token or total Gemini streaming time. These sums omit intervening work and
browser rendering, and are not browser-measured end-to-end latency.

| Test | Procedure / conditions | Sample size |
| --- | --- | --- |
| Backend time to first token and complete answer | Sum recorded embedding, search, and first-token or total model timings; cold versus warm runs | 20 trials (Q01–Q20): 1 cold start, 19 warm runs |
| Source-field presence | Count nonempty, non-N/A entries in `RAG_Citations`; not an answer-level citation check | 40 answerable questions |
| Answer citation presence, accessibility, relevance, and claim support | Manual audit not carried out | Future work |
| Insufficient-information handling | Scored as in Section 6.2 | 10 out-of-scope questions |
| Error / quota handling | No deliberate stress test. The 20 trial rows record no errors; a temporary HTTP 404 outage on the remote Modal BGE-M3 endpoint occurred earlier in testing. | 20 logged trials; earlier outage reported separately |

### 6.4 User comprehension and experience

A user study template was prepared: 5 to 10 participants complete two tasks
with the app and with manual website search, followed by comprehension
questions and the System Usability Scale (SUS) [13]. The study has not been
conducted.

> **PENDING:** State whether the study will be conducted or moved to future
> work. If conducted, specify recruitment, consent and privacy procedures,
> task order, success criteria, and the comprehension rubric. Do not collect
> unnecessary personal information.

## 7. Results and Discussion

> **PENDING:** Section 7.1 reports the workbook results of December 18,
> 2026. The baseline scores have been merged from the earlier workbook and
> still need review. The user study is not yet available. Replace the
> remaining placeholders with measured results or state that the work was
> not performed.

### 7.1 Answer quality and retrieval

| Measure | RAG result | No-RAG baseline | Sample / notes |
| --- | --- | --- | --- |
| Answer correctness | 48.75% | 76.25% | 40 questions labeled answerable: RAG scores 15 fully correct, 9 partial, 16 wrong; no-RAG scores 26 fully correct, 9 partial, 5 wrong |
| Insufficient-information handling score | 95% | 0% | Mean over 10 questions labeled out of scope: RAG scores 9 as 1 and 1 as 0.5; all no-RAG scores are 0 |
| Overall score | 58% | 61% | Mean of the scores across all 50 questions |
| Context precision | 0.365 | Not applicable | Mean over 39 answerable questions; Q29 has no recorded RAGAS score |
| Faithfulness | 0.966 | Not applicable | Mean over the same 39 questions |

Only Ingestor Mode was evaluated; Files Mode was not tested. The low context
precision score concerns the document passages retrieved for each question,
not the conversation history. It suggests that, when the questions were
searched again, relevant passages were often missing or not ranked near the
top. Mean context
precision was 0.77 for answers scored 1, 0.38 for answers scored 0.5, and
0.00 for answers scored 0. Faithfulness is high, but many answers report that
some or all requested information is absent; such answers can be faithful
without answering the question. Examples: for Q01 (residence needed before joining NHI), the
answer gave the 6-month rule but declined to confirm it for foreign students;
the re-retrieved chunk did not mention them (scored 0.5). For Q11
(copayment exemptions), the answer used content from ministry reports and
missed the exemptions in Article 48 of the NHI Act (scored 0.5).

The 95% and 0% figures are mean rubric scores, not binary refusal pass rates.
An answer from the baseline is scored 0 on these questions under the current
rule even if it is factually correct. Different prompts or web-search access
also limit comparisons between the systems.

> **PENDING:** Review the merged baseline scores and their scoring criteria,
> especially Q02, Q32, Q37 and Q38, which were provisionally rescored against
> the recorded answers. Check the original responses and the dated references.
> Confirm the scores of Q29 (which has an answer but no RAGAS scores), Q43
> (a refusal question scored 0.5), and Q50 (the answer also echoed the topic
> of Q45), and review the 0.5 scores of Q01 and Q19. For Q29, distinguish
> agreement with the indexed snapshot from legal correctness on the test
> date: the reference and answer quote older penalties, while the baseline
> mentions later amendments. Check the dated authoritative law before
> rescoring. Update the table if the scores change.

### 7.2 Reliability, citation checks, and latency

| Measure | Result | Conditions / sample size |
| --- | --- | --- |
| Total backend time to first token: median / P90 | Warm: 2.441 s / 3.334 s (mean 2.708 s); Cold start (Q01): 25.904 s | 20 trials (Q01–Q20): 1 cold start, 19 warm runs (Ingestor Mode, remote Modal BGE-M3, gemini-3.5-flash-lite) |
| Total backend time to complete answer: median / P90 | Warm: 2.959 s / 3.998 s (mean 3.333 s; max 8.055 s on Q06); Cold start (Q01): 26.189 s | Same 20 trials (Q01–Q20); Q06 includes a 5.504 s remote embedding spike |
| Source/citation field populated | 35 of 40 questions labeled answerable; 5 marked N/A | Counts workbook entries, not verified citations within answers |
| Answer citations present, accessible, relevant, and supporting claims | Not audited | Future work |
| Failures and quota errors | 0 failures or quota errors in the 20 logged trials; 1 temporary HTTP 404 outage from the remote Modal BGE-M3 endpoint occurred earlier during testing | Observed across the 50-question run (20 logged latency trials); no deliberate stress test |

Here, total backend time means the sum of the measured components described
in Section 6.3, not all backend or browser overhead. P90 is the 90th
percentile [15]: a summary of the slower end of the measurements. Here it uses
the inclusive percentile calculation on the 19 warm runs.

![Latency across the 20 evaluation trials](../tests/debug_mode/evaluation_latency.png)

*Figure 14. Total measured backend RAG timings across 20 evaluation trials
(Q01–Q20) in Ingestor Mode (remote Modal BGE-M3 embeddings,
tku_admin_scraped_bge_m3_v1, gemini-3.5-flash-lite). Left: per-trial summed
time to the first model token and to complete the answer for the 19 warm runs
(Q02–Q20), labeled TTFT and complete answer in the figure,
showing warm medians (2.44 s TTFT; 2.96 s complete) and the Q06 embedding
spike (8.06 s total). Right: comparison between warm medians (n = 19) and the
initial Modal cold start on Q01 (n = 1; 25.90 s TTFT, 26.19 s complete). All
times are in seconds; figure labels are rounded to two decimal places. These
sums exclude browser and other intervening overhead.*

### 7.3 User comprehension and experience

| Measure | Result | Participants / tasks |
| --- | --- | --- |
| Comprehension score | [PENDING or not conducted] | [PENDING] |
| Correct task completion and time | [PENDING or not conducted] | [PENDING] |
| SUS score, if administered | [PENDING or not conducted] | [PENDING] |
| Manual-search comparison, if conducted | [PENDING or not conducted] | [PENDING] |

> **PENDING:** Discuss observed issues, study limitations, and whether
> comprehension and accuracy goals from the preliminary presentation were
> met. Do not infer improved comprehension from usability or speed alone.

### 7.4 API quotas and economics

> **PENDING:** This section may not be completed, or may be deleted. Section
> 4.4 already states that the actual free-tier limits are unclear and were not
> measured. If this section is deleted, also update the objectives table in
> Section 2.3 and the introduction reference to quotas; Section 8.2 keeps
> quota analysis as future work. If kept, report only observed usage and
> verified prices.

Report **observed** quota behavior separately from **estimated** costs. State
the provider, plan, region, model, date checked, quota units, and whether
pricing or limits were actually verified. Free tiers may be conditional or
change over time; an available free tier is not a guarantee of zero cost.

| Service / operation | Plan and date checked | Quota / price source | Observed usage | Observed charge or estimated cost |
| --- | --- | --- | --- | --- |
| Gemini chat | [PENDING] | [PENDING: official URL] | [PENDING] | [PENDING] |
| Gemini PDF / query embeddings | [PENDING] | [PENDING: official URL] | [PENDING] | [PENDING] |
| Qdrant storage / requests | [PENDING] | [PENDING: official URL] | [PENDING] | [PENDING] |
| Modal query embeddings, if used | [PENDING] | [PENDING: official URL] | [PENDING] | [PENDING] |
| Hosting and other relevant services | [PENDING] | [PENDING: official URL] | [PENDING] | [PENDING] |

**Illustrative estimation template — not a result:**

- Workload: [PENDING] questions per day × [PENDING] days per month.
- Estimate chat input/output tokens per question and apply the relevant
  model's input/output rates, accounting for any applicable free allowance.
- Estimate embedding workload separately for document indexing and queries.
- Add applicable Qdrant, Modal, hosting, storage, and other charges; state
  whether idle resources, cold starts, retries, and taxes are included.
- Compare the estimate with observed usage or bills if available. Avoid
  claiming an average cost per user without a stated usage model.

> **PENDING:** Document request-per-minute / token-per-minute or other relevant
> quotas, the date and source of each limit, how limits affected experiments,
> and any quota errors actually observed.

## 8. Limitations, Future Work, and Conclusion

### 8.1 Limitations

Confirmed limitations (known from the design, the code, or the project work):

- Chat history is displayed but not used for retrieval or answer generation.
  An ambiguous follow-up may therefore retrieve irrelevant passages or lack
  the information needed to answer, even when earlier turns clarify it.
- Indexing the crawled corpus took more than 10 days (Section 3.4), which
  discouraged changing or expanding the dataset. The cause was not
  investigated, so refreshing or extending the index is costly until it is
  understood.
- The application depends on external services, quotas, deployment settings,
  and network availability. Different embedding models require compatible
  collections.
- Browser confirmation and resource caching are process-local mechanisms,
  not durable cross-worker coordination or user authentication.
- Test-set size, automated judging (RAGAS), participant recruitment, or a
  lack of a user study may limit the conclusions.
- Healthcare and administrative information can be consequential; users
  should verify current requirements with authoritative sources.

Possible limitations (not established, because the 50-question test set is too small to confirm or rule them out):

- The indexed sources may be incomplete, stale, unavailable, or outside the
  language and topic coverage needed by a user. The corpus is a one-time
  snapshot, and some pages could not be collected because of HTTP
  rejections.
- The number of retrieved chunks is fixed at 4 in the code and was not tuned
  or compared with other values (Section 3.3), so it may be too low to cover
  some questions or too high for others.
- Retrieved chunks may omit necessary context; generated answers and
  citations can be incorrect or unsupported despite grounding instructions.

> **PENDING:** Add privacy and data-handling considerations based on the
> deployed configuration and provider terms (for example, questions are sent
> to Modal and Gemini).

### 8.2 Future work

| Limitation / opportunity | Proposed next step | Evidence / rationale |
| --- | --- | --- |
| Source coverage and freshness | Expand the source collection and schedule recurring ingestion jobs to refresh the index when source documents change; monitor job outcomes and source availability | The current corpus is a one-time snapshot; refresh frequency and change detection need further design |
| Evaluation set and methodology | Expand the test set, especially for administrative topics; independently review references and answerability labels, clarify scoring, and record baseline settings and original retrieved passages. Use the set and RAGAS as repeatable regression tests after changes | The current set has 50 questions, baseline settings need confirmation, and RAGAS used re-retrieved passages (Sections 6.1–6.2) |
| Ingestor throughput | Profile the Ingestor to find the bottleneck, then test GPU embedding, larger or overlapped batches, a closer Qdrant region, alternative upload methods, and removing repeated page content before chunking; add incremental refresh for changed pages only | Observed: more than 10 days to index (Section 3.4); causes are untested hypotheses |
| Retrieval quality | Test other numbers of retrieved chunks, chunk sizes, overlap and reranking; combine dense BGE-M3 vectors with keyword or sparse search [16] and consider metadata filters | The fixed k = 4 was not tuned, and re-retrieved context precision was low; the alternatives have not been tested |
| Citations and factual support | Audit whether answer citations are present, accessible, relevant and supportive of claims, using human and automated checks; improve source display and clickable URLs where needed | The workbook counts populated source fields, not verified answer-level citations (Section 7.2) |
| User comprehension and usability | Conduct a user study with representative tasks and comprehension questions, and assess usability, for example with SUS | A study template was prepared but no participants were tested (Section 6.4) |
| Authentication, rate limiting, and privacy | Add real user authentication, per-user rate limits, and a reviewed privacy and data-retention policy for questions sent to external providers | Current browser confirmation and caching are process-local (Section 8.1) |
| Quotas, deployment, and cost | Monitor usage, latency, errors and token consumption; assess resource sizing, provider alternatives, quotas and costs under realistic workloads | Production capacity and costs have not been measured (Sections 4.4 and 7.4) |
| Follow-up questions | Assess context-aware retrieval and bounded conversation history in the generation prompt | Previous turns are displayed but not used in answering (Section 8.1) |
| Files Mode data source | Migrate the PDFs used by Files Mode from the sample files hardcoded in the repository to a Google Cloud Storage bucket | Files Mode currently indexes only 921 points from the sample files (Section 3.2) |
| Chat model flexibility | Add a provider-neutral model layer so the chat model can be switched by configuration among Gemini, OpenAI, xAI, and open-weight models (hosted or self-hosted), with the same prompt and evaluation run on each | Currently only Gemini models are offered (Section 3.3); this would support comparisons of cost and quality |
| User interface and front-end | Redesign the interface and separate the front-end from the Python back-end: expose retrieval and generation as an API and build the UI in a dedicated web framework (for example Next.js), with better source display, streaming answers, and mobile support | The current UI is a single Streamlit app; a separate front-end could support further product development |

### 8.3 Conclusion

This project built a question-answering application to help international
students explore Taiwanese healthcare and administrative information. Its
evaluated Ingestor Mode searches 315,953 indexed passages from official,
predominantly Chinese-language sources and provides source information with its
answers. The application also supports a separate path for local PDF files.

The architecture reflects the team's resource constraints. Multilingual BGE-M3
embeddings support searching Chinese documents with English questions, Qdrant
stores the indexed passages, and Gemini generates answers from retrieved
content. Managed services and free tiers made the prototype feasible without a
project budget, but introduced dependencies on provider availability and
quotas. Free-tier limits also influenced the choice of chat model, illustrating
the trade-off between available resources and model selection. Indexing the
corpus took more than 10 days, making expansion and refresh costly in time.
Production costs and capacity remain unmeasured.

The Ingestor Mode evaluation produced mixed results. The app often recognized when the
requested information was unavailable, but its answers to questions labeled
answerable scored lower than the provisional results from prompting Gemini
directly. A separate review of retrieved document passages (RAGAS) also pointed to
opportunities to improve search. The scores and their limitations are
discussed in Section 7.1.

The findings are limited by the small test set, provisional scores, baseline
settings that were not confirmed for every question, and the lack of an
answer-level citation audit or user study. The prototype provides a foundation
for helping students explore official information; further evaluation is needed
to understand how well it supports them in practice and how it compares with
general chat models.

For future work, the first priority is to expand and regularly refresh the
source collection, particularly for administrative topics, while making
indexing more practical. The second is to expand and independently review the
test set and improve evaluation records. Further work should improve retrieval,
audit citations, study usability, and measure costs and capacity under realistic
usage. Until then, users should treat the app as a starting point and verify
important information with current official sources.

## Glossary

| Term | Simple explanation |
| --- | --- |
| API (application programming interface) | A defined way for software to request a service or exchange data. |
| BGE-M3 | A multilingual embedding model used to represent text for search. |
| Baseline | A comparison approach used to help interpret a system's results. |
| Checkpoint | A saved record of progress that lets an interrupted job resume. |
| Chunk | A smaller passage split from a longer document for indexing and retrieval. |
| Collection (Qdrant) | A named group of stored vectors and associated information. |
| Context | Text supplied to a model for a particular request; here, usually retrieved document passages. |
| Context precision | A RAGAS measure of whether relevant retrieved passages are ranked ahead of less relevant ones. |
| Corpus | The collection of documents or records used as a source of information. |
| Cosine similarity | A way to compare the direction of two vectors, often used to rank similar text. |
| Crawler / scraper | Software that visits websites and collects pages or other content. |
| Debug Mode | An app view that exposes details such as retrieval information and backend timings. |
| Deduplication | Removing repeated copies of the same content. |
| Embedding | A numerical representation of text that supports comparison by similarity. |
| Endpoint | A network address at which a software service accepts requests. |
| Faithfulness | A RAGAS measure of whether an answer's claims are supported by the assessed context. |
| Files Mode | The app's retrieval path for locally supplied PDF files. |
| Gemini | Google's family of AI models; this project uses Gemini for answer generation and, in Files Mode, embeddings. |
| Grounding | Connecting a generated answer to supplied source material. |
| Hybrid search | A search approach combining methods such as vector similarity and keyword matching. |
| Indexing | Preparing and storing information so it can be searched later. |
| Ingestor | The separate application that processes collected records and stores their searchable representations. |
| Ingestor Mode | The app's retrieval path using records previously indexed by the Ingestor. |
| JSONL (JSON Lines) | A text format that stores one JSON value on each line. |
| LangChain | A software framework providing tools for building applications with language models. |
| Latency | The time taken for a response or processing step. |
| LLM (large language model) | An AI model trained to process and generate language. |
| Modal | A cloud platform used here to run the remote BGE-M3 query embedding service. |
| P90 (90th percentile) | A value at or below which 90% of observations fall, subject to the calculation method. |
| Prompt | Instructions and input supplied to an AI model for a request. |
| Qdrant | A vector database used to store and search the project's embeddings. |
| Quota / rate limit | A provider's limit on resource use or the frequency of requests. |
| RAG (retrieval-augmented generation) | An approach that retrieves source passages and supplies them to a model to help generate an answer. |
| RAGAS | A toolkit for assessing aspects of retrieval-augmented generation. |
| Reranking | Reordering search results using an additional relevance assessment. |
| Retrieval | Searching for passages relevant to a question. |
| Snapshot | A captured version of a dataset at a particular time. |
| Streamlit | The Python framework used to build the app's web interface. |
| SUS (System Usability Scale) | A standardized questionnaire for assessing perceived usability. |
| Vector database | A database designed to store and search numerical representations such as embeddings. |

## References

[1] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. <https://arxiv.org/abs/2005.11401>. Accessed December 18, 2026.

[2] GeeksforGeeks, "NLP vs LLM" (as cited in the preliminary presentation): <https://www.geeksforgeeks.org/nlp/nlp-vs-llm/>. Accessed December 18, 2026.

[3] BentoML, "Building RAG with open-source and custom AI models" (as cited in the preliminary presentation): <https://www.bentoml.com/blog/building-rag-with-open-source-and-custom-ai-models>. Accessed December 18, 2026.

[4] Qdrant, "Vectors," <https://qdrant.tech/documentation/manage-data/vectors/>.
Accessed December 19, 2026.

[5] Official Taiwanese sources collected for the corpus (around November 28,
2026): Ministry of Health and Welfare, <https://www.mohw.gov.tw> (including
`dep.mohw.gov.tw` and the MOHW legal database, `mohwlaw.mohw.gov.tw`);
National Health Insurance Administration, <https://www.nhi.gov.tw> (including
`data.nhi.gov.tw` and attachments on `media.nhi.gov.tw`); Laws & Regulations
Database of the Republic of China (Taiwan), <https://law.moj.gov.tw>. Accessed
December 19, 2026.

[6] J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, "BGE
M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text
Embeddings Through Self-Knowledge Distillation," arXiv:2402.03216, 2024.
<https://arxiv.org/abs/2402.03216>. Accessed December 19, 2026.

[7] "JSON Lines," <https://jsonlines.org/>. Accessed December 19, 2026.

[8] "Cosine similarity," Wikipedia: <https://en.wikipedia.org/wiki/Cosine_similarity>. Accessed December 18, 2026.

[9] Streamlit documentation, <https://docs.streamlit.io>, including "Caching
overview," <https://docs.streamlit.io/develop/concepts/architecture/caching>; Qdrant
documentation, <https://qdrant.tech/documentation/>; Google, Gemini API
documentation, <https://ai.google.dev/gemini-api/docs>; BAAI, "bge-m3" model
card, <https://huggingface.co/BAAI/bge-m3>; Modal documentation,
<https://modal.com/docs>. Accessed December 19, 2026.

[10] LangChain, "LangChain overview,"
<https://docs.langchain.com/oss/python/langchain/overview>, and "Embedding model
integrations," <https://docs.langchain.com/oss/python/integrations/embeddings>.
Accessed December 19, 2026.

[11] Chroma, "Introduction," <https://docs.trychroma.com/docs/overview/introduction>.
Accessed December 19, 2026.

[12] Google, "Gemini Developer API pricing,"
<https://ai.google.dev/gemini-api/docs/pricing>; Google, "Rate limits,"
<https://ai.google.dev/gemini-api/docs/rate-limits>; Qdrant, "Pricing,"
<https://qdrant.tech/pricing/>; Modal, "Pricing," <https://modal.com/pricing>.
Accessed December 19, 2026.

[13] S. Es, J. James, L. Espinosa-Anke, and S. Schockaert, "RAGAS: Automated
Evaluation of Retrieval Augmented Generation," in *Proc. EACL 2024: System
Demonstrations*, 2024. <https://arxiv.org/abs/2309.15217>. Accessed December
19, 2026. J. Brooke, "SUS: A 'quick and dirty' usability scale," in
*Usability Evaluation in Industry*, P. W. Jordan et al., Eds. London: Taylor &
Francis, 1996, pp. 189–194.

[14] Ragas documentation, "Context Precision,"
<https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/>,
and "Faithfulness,"
<https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/>.
Accessed December 19, 2026.

[15] NIST/SEMATECH, "Percentiles," *e-Handbook of Statistical Methods*,
<https://www.itl.nist.gov/div898/handbook/prc/section2/prc262.htm>. Accessed
December 19, 2026. This is a general explanation; the report's P90 uses the
inclusive calculation stated in Section 7.2.

[16] Qdrant, "Hybrid and Multi-Stage Queries,"
<https://qdrant.tech/documentation/search/hybrid-queries/>. Accessed December
19, 2026.

## Appendices

### Appendix A — Dataset inventory

The corpus uses the official MOHW, NHI and Laws & Regulations Database hosts
listed in Section 3.1 and reference [5], configured in
[main.json](../data/sources/main.json) and crawled around November 28, 2026.
Approved hosts were crawled to depth 2; linked laws were collected from
`law.moj.gov.tw`, and NHI PDF attachments from `media.nhi.gov.tw`.

Selection criteria were official public sources, Chinese-language pages, at
most 200,000 characters per document and 30 MB per file, with duplicates
removed. The preview reported 17,261 valid records, of which 17,253 were
selected for indexing; eight unverified candidate records were excluded and
none were empty. The selected records comprised 17,228 records from crawled
sites (the `gov` section) and 25 from directly specified sources. They
contained 230,964,109 characters; using 1,000-character chunks with
200-character overlap, the Ingestor estimated 315,953 chunks.

The Ingestor Mode snapshot, `tku_admin_scraped_bge_m3_v1`, holds 315,953
points (BGE-M3, 1,024-dimensional cosine vectors), matching the estimated
chunk count. The Files Mode showcase collection,
`tku_admin_pdf_gemini_embedding_001_v1`, holds 921 points (3,072-dimensional
cosine vectors) from the sample files hardcoded in the repository. Both are in
the same Qdrant Cloud cluster in the Seoul region.

A later Ingestor re-run read all 17,261 records and skipped every one in 36
seconds without embedding anything, indicating that the resume checkpoint
matched the previously processed records.

### Appendix B — Evaluation workbook

The evaluation questions, reference answers, system responses, scores, timing
log and user-study template are in
[RAG_Evaluation_Suite.xlsx](RAG_Evaluation_Suite.xlsx).

### Appendix C — Experimental configuration

| Setting | Evaluation configuration |
| --- | --- |
| Retrieval path | Ingestor Mode |
| Qdrant collection | `tku_admin_scraped_bge_m3_v1` (315,953 points) |
| Query embedding | BGE-M3 (1,024 dimensions) through the remote Modal endpoint |
| Retrieval | Up to four chunks by cosine similarity |
| Chat model | `gemini-3.5-flash-lite` (the application default) |
| Generation settings | Library defaults; the application does not set temperature or other parameters |

The application's fixed grounding prompt uses the following template. The
placeholders are replaced with the retrieved document passages and current
question:

> You are a reliable administrative and healthcare assistant for international students in Taiwan.
> Answer the user's question using ONLY the provided official document context below.
> If the answer cannot be found in the context, state clearly that the provided documents do not contain that information—do not guess or hallucinate.
> Always cite the source title and URL for web content, or the filename and page number for PDF content.
>
> Context: `{context}`
>
> Question: `{question}`
>
> Answer:

**No-RAG baseline:** Questions prompted directly to Gemini without the app's
retrieved passages. The model, prompt and search settings remain to be
confirmed for each question (Section 6.2).

**RAGAS:** Context precision and faithfulness were scored separately using a
Gemini judge at temperature 0 and later re-retrieved document passages. The
script default is `gemini-3.8-flash`; the judge model used remains to be
confirmed. Q29 had no recorded RAG answer when RAGAS was run, so the means
cover 39 questions.

**Latency:** 20 logged trials (Q01–Q20), comprising one cold start and 19 warm
runs. Results are from the December 18, 2026 workbook; the four provisional
baseline score revisions are described in Section 7.1.

### Appendix D — Additional screenshots

The following screenshots illustrate application behavior, configuration, and
point-in-time service information. They are not a comprehensive assessment of
answer quality, free-tier limits, performance, or project costs.

![Google Cloud quota dashboard comparing Gemini model request limits](../tests/GCP/quotas_switch_free_model.png)

*Figure D.1. Google Cloud quota dashboard showing the free-tier request
limits and usage displayed for the two Gemini models during testing. The
capture date is unconfirmed; limits and usage may change.*

![Modal dashboard showing usage of the BGE-M3 embedding service](miscellaneous/modal_API_snapshot.png)

*Figure D.2. Modal dashboard showing BGE-M3 service usage during an early test
on December 2, 2026. The displayed amount is a snapshot, not the total cost
of the project or a cost-per-question estimate.*

![Files Mode answering a question using local PDF documents](miscellaneous/files_mode_QA.png)

*Figure D.3. Example question and response in Files Mode, with PDF source
names and page numbers. This illustration does not establish answer accuracy;
Files Mode was not part of the 50-question evaluation.*

![Files Mode debug view showing a stored PDF text chunk](miscellaneous/files_mode_embeddings.png)

*Figure D.4. Files Mode debug view of a stored PDF text chunk, its source page
and identifier, and the 3,072-dimensional vector size.*

![Ingestor Mode example with Gemini 4 Hydrogen selected](miscellaneous/ingestor_mode_Gemini_4_Hydrogen.png)

*Figure D.5. Example Ingestor Mode response with remote BGE-M3 embeddings and
Gemini 4 Hydrogen selected. This is an illustration, not the model
configuration used for the reported evaluation.*

![Modal configuration showing resources for the embedding service](miscellaneous/modal_free_tier.png)

*Figure D.6. Modal service configuration showing a four-core CPU request,
8,192 MiB of requested memory, and no GPU. These are service settings, not a
statement of general free-tier limits.*

![Modal dashboard showing embedding service performance metrics](miscellaneous/modal_metrics.png)

*Figure D.7. Modal service metrics for calls, execution, queue time, and
latency over the displayed period. The dashboard's end-to-end metric concerns
the Modal service, not browser-to-answer latency for the complete application.*

![Modal dashboard showing a list of embedding service requests](miscellaneous/modal_requests.png)

*Figure D.8. Modal dashboard showing example embedding-service requests and
their startup times, execution times, and response statuses. These are
individual service calls, not a complete record of evaluation trials.*

![Qdrant dashboard showing the two document collections](miscellaneous/qdrant_collections.png)

*Figure D.9. Qdrant collections for Files Mode and Ingestor Mode, showing
approximately 921 and 315,953 points respectively.*

![Qdrant dashboard showing free-tier cluster resources and usage](miscellaneous/qdrant_free_tier.png)

*Figure D.10. Qdrant free-tier cluster configuration and resource usage at
the time of capture. Usage and service limits may change.*
