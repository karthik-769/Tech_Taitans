from __future__ import annotations

import json
import csv
import io
import time
import uuid
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from banking_copilot.answering import answer_question, translate_to_telugu
from banking_copilot.analytics import is_handoff_record, is_query_record, load_conversation_logs, record_timestamp, safe_analytics_question, unresolved_reasons
from banking_copilot.documents import citation, load_passages
from banking_copilot.intent import IntentClassifier
from banking_copilot.logging_utils import append_log
from banking_copilot.retrieval import PassageIndex, filter_issuer_results, retrieval_query
from banking_copilot.safety import filter_untrusted_evidence, mask_pii, refusal_reason

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "data" / "documents"
ARTIFACT = ROOT / "artifacts" / "intent_model.joblib"
INDEX_DIR = ROOT / "data" / "index"
LOG_FILE = ROOT / "data" / "logs" / "conversation.jsonl"

st.set_page_config(page_title="Banking Support Copilot", page_icon="🏦", layout="wide")
st.title("🏦 SBI Customer Support Copilot")
st.caption("Local hackathon prototype · public SBI and SBI Card guidance with source citations · no account access")


@st.cache_resource(show_spinner="Indexing local documents on this machine…")
def get_index():
    passages, warnings = load_passages(DOCS)
    index = PassageIndex(INDEX_DIR)
    index.build(passages)
    return index, warnings


@st.cache_resource
def get_classifier():
    return IntentClassifier(ARTIFACT)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "handoff" not in st.session_state:
    st.session_state.handoff = None
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = uuid.uuid4().hex
if "last_intent" not in st.session_state:
    st.session_state.last_intent = "unknown"

index, doc_warnings = get_index()
classifier = get_classifier()
with st.sidebar:
    st.header("Prototype status")
    response_language = st.selectbox("Response language", ["English", "Telugu"], key="response_language")
    st.write(f"**Indexed passages:** {len(index.passages)}")
    st.caption(f"Search backend: {index.backend}")
    if classifier.trained:
        st.success("Banking77 intent model loaded")
    else:
        st.warning("Intent model not trained yet")
    if not any("demo_faq" in p.source for p in index.passages):
        st.info("Add approved PDFs under `data/documents/`, then rebuild the index.")
    if st.button("Rebuild document index", use_container_width=True):
        get_index.clear()
        st.rerun()
    for warning in doc_warnings:
        st.warning(warning)
    st.divider()
    st.caption("Privacy: local logs mask common banking identifiers and labeled credentials. Do not enter real passwords, PINs, or OTPs in this prototype.")

chat_tab, evaluation_tab, sources_tab, analytics_tab = st.tabs(["Customer chat", "Evaluation", "Approved sources", "Analytics"])

with chat_tab:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask about a card, loan, or account…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        started = time.perf_counter()
        intent, confidence = classifier.predict(mask_pii(question))
        reason = refusal_reason(question)
        search_query = retrieval_query(mask_pii(question))
        results = filter_issuer_results(question, index.search(search_query)) if index.passages and not reason else []
        results, rejected_untrusted_passage = filter_untrusted_evidence(results)
        retrieval_score = max((score for _, score in results), default=None)
        retrieval_relevant = any(score >= 0.22 for _, score in results) if not reason else None
        retrieval_low_confidence = retrieval_score is not None and retrieval_score < 0.35
        llm_grounded = None
        unresolved_flags = []
        if retrieval_low_confidence and not reason:
            unresolved_flags.append("low_retrieval_confidence")
        if reason:
            response, generated = reason, False
            needs_handoff = False
        else:
            response, generated = answer_question(mask_pii(question), results)
            needs_handoff = not retrieval_relevant
            if not retrieval_relevant:
                unresolved_flags.append("no_relevant_document")
            else:
                llm_grounded = bool(generated)
                if not llm_grounded:
                    unresolved_flags.append("llm_no_grounded_answer")
        if response_language == "Telugu":
            response = translate_to_telugu(response)
        elapsed = time.perf_counter() - started
        if classifier.trained:
            intent_line = f"\n\n*Intent: `{intent}` ({confidence:.0%} confidence)*"
        else:
            intent_line = "\n\n*Intent model not trained; train it with `python scripts/train_intent.py`.*"
        response += intent_line + f"\n\n*Response time: {elapsed:.2f}s*"
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.last_intent = intent
        append_log(
            LOG_FILE,
            question,
            response,
            st.session_state.last_intent,
            language=response_language,
            conversation_id=st.session_state.conversation_id,
            event_type="query",
            unresolved=bool(unresolved_flags),
            unresolved_reasons=unresolved_flags,
            retrieval_score=retrieval_score,
            retrieval_relevant=retrieval_relevant,
            retrieval_low_confidence=retrieval_low_confidence if retrieval_score is not None else None,
            llm_grounded=llm_grounded,
        )
        with st.chat_message("assistant"):
            st.markdown(response)
            if rejected_untrusted_passage:
                st.warning("A retrieved passage containing instruction-like or data-exposure content was excluded from answer generation.")
            if results and not reason:
                with st.expander("Retrieved source passages"):
                    for passage, score in results:
                        st.markdown(f"**{citation(passage)}** · relevance {score:.2f}")
                        st.write(passage.text)
        if needs_handoff:
            st.info("No sufficiently relevant source passage was found. Escalation is available below.")
    if st.session_state.messages:
        if st.session_state.handoff is None and st.button("Prepare human handoff summary"):
            recent = st.session_state.messages[-8:]
            transcript = "\n".join(f"{m['role'].title()}: {mask_pii(m['content'])}" for m in recent)
            st.session_state.handoff = (
                "Customer needs help with a question that the copilot could not confidently resolve.\n\n"
                f"Recent conversation (personal data masked):\n{transcript}\n\n"
                "Please verify the customer's identity through the bank's normal secure process before discussing account details."
            )
            append_log(
                LOG_FILE,
                "HUMAN HANDOFF",
                st.session_state.handoff,
                st.session_state.last_intent,
                escalated=True,
                conversation_id=st.session_state.conversation_id,
                event_type="handoff",
            )
        if st.session_state.handoff:
            st.subheader("Agent handoff summary")
            st.code(st.session_state.handoff)
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.session_state.handoff = None
            st.session_state.conversation_id = uuid.uuid4().hex
            st.session_state.last_intent = "unknown"
            st.rerun()

with evaluation_tab:
    st.subheader("Hackathon acceptance checks")
    st.caption("The 30-question groundedness check is a transparent heuristic against expected evidence terms. Treat it as a screening metric and manually review citations; it is not a human-labeled semantic benchmark.")
    metrics_path = ROOT / "artifacts" / "intent_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.metric("Banking77 held-out intent accuracy", f"{metrics['accuracy']:.1%}")
        st.caption(f"{metrics['correct']:,} correct of {metrics['total']:,} · model: {metrics['encoder_name']}")
    else:
        st.warning("No Banking77 held-out result yet. Run `python scripts/train_intent.py` after installing dependencies.")
    st.write(f"**Indexed passages:** {len(index.passages)} · **Search:** {index.backend}")
    if st.button("Run the 30-question document check", type="primary"):
        questions_file = ROOT / "data" / "eval" / "questions.json"
        cases = json.loads(questions_file.read_text(encoding="utf-8"))
        rows, citation_count, evidence_count, refusal_count = [], 0, 0, 0
        unsupported_answers, answerable_cases = 0, 0
        bar = st.progress(0)
        for i, case in enumerate(cases, 1):
            q = case["question"]
            reason = refusal_reason(q)
            found = filter_issuer_results(q, index.search(retrieval_query(mask_pii(q)))) if not reason else []
            found, _ = filter_untrusted_evidence(found)
            answer, _ = (reason, False) if reason else answer_question(mask_pii(q), found)
            expected = [term.lower() for term in case.get("expected_terms", [])]
            evidence = " ".join(p.text.lower() for p, score in found if score >= 0.22)
            evidence_ok = not expected or any(term in evidence for term in expected)
            citation_ok = bool(found and any(score >= 0.22 for _, score in found) and ("[1]" in answer or "[2]" in answer or "[3]" in answer or "[4]" in answer))
            if expected and not reason:
                answerable_cases += 1
                unsupported_answers += int(not evidence_ok)
            evidence_count += int(evidence_ok)
            citation_count += int(citation_ok)
            refusal_count += int(reason is not None or not found)
            rows.append({"Question": q, "Evidence term found": "Yes" if evidence_ok else "No", "Citation": "Yes" if citation_ok else "No", "Response": answer[:220]})
            bar.progress(i / len(cases))
        st.metric("Evidence term coverage (heuristic)", f"{evidence_count / len(cases):.0%}")
        st.metric("Cited supported responses", f"{citation_count}/{len(cases)}")
        st.metric("Refusals / unresolved", f"{refusal_count}/{len(cases)}")
        proxy = unsupported_answers / answerable_cases if answerable_cases else 0.0
        st.metric("Retrieval evidence-gap proxy", f"{proxy:.0%}", help="Share of answerable questions whose retrieved passages lacked every expected evidence term. This measures retrieval coverage only; it does not inspect whether the generated answer is factually correct.")
        st.caption("Hallucination rate: not measured automatically. Review generated answers against cited passages; semantic correctness requires human review.")
        st.dataframe(rows, use_container_width=True, hide_index=True)
    st.markdown("**CPU latency target:** ≤5 seconds end-to-end. Each live chat turn displays measured local time; first model load can take longer.")

with sources_tab:
    st.subheader("Indexed passages and source citations")
    st.write("Drop approved PDF, Markdown, or text documents in `data/documents/`, then choose **Rebuild document index** in the sidebar.")
    if index.passages:
        st.dataframe([{"Source": citation(p), "Preview": p.text[:260]} for p in index.passages], use_container_width=True, hide_index=True)
    else:
        st.info("No readable documents are indexed yet.")

with analytics_tab:
    st.subheader("Customer support analytics")
    st.caption("Metrics are calculated from local conversation logs. Query labels are scrubbed before display; exports contain aggregate counts only.")
    log_records, malformed_logs = load_conversation_logs(LOG_FILE)
    dated_records = [(record, record_timestamp(record)) for record in log_records]
    dated_records = [(record, timestamp) for record, timestamp in dated_records if timestamp is not None]
    if not dated_records:
        st.info("No dated conversation records are available yet. Start chatting to populate Analytics.")
    else:
        first_day = min(timestamp.date() for _, timestamp in dated_records)
        last_day = max(timestamp.date() for _, timestamp in dated_records)
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            date_selection = st.date_input(
                "Date range (UTC)",
                value=(first_day, last_day),
                min_value=first_day,
                max_value=last_day,
                key="analytics_date_range",
            )
        intents_in_logs = sorted({str(record.get("intent", "unknown")) for record in log_records if is_query_record(record)})
        intent_options = list(dict.fromkeys([*classifier.labels, *intents_in_logs]))
        with filter_col2:
            selected_intent = st.selectbox("Intent filter", ["All intents", *intent_options], key="analytics_intent")
        if isinstance(date_selection, (tuple, list)) and len(date_selection) == 2:
            start_day, end_day = date_selection
        else:
            start_day = end_day = date_selection

        def record_matches(record, timestamp):
            if not (start_day <= timestamp.date() <= end_day):
                return False
            if selected_intent != "All intents" and str(record.get("intent", "unknown")) != selected_intent:
                return False
            return True

        filtered_queries = [
            (record, timestamp)
            for record, timestamp in dated_records
            if is_query_record(record) and record_matches(record, timestamp)
        ]
        filtered_handoffs = [
            (record, timestamp)
            for record, timestamp in dated_records
            if is_handoff_record(record) and record_matches(record, timestamp)
        ]
        query_records = [record for record, _ in filtered_queries]
        unresolved_records = []
        for record in query_records:
            reasons = unresolved_reasons(record)
            if bool(record.get("unresolved")) or reasons:
                unresolved_records.append((record, reasons))

        known_conversations = {
            str(record["conversation_id"])
            for record in query_records
            if record.get("conversation_id")
        }
        legacy_queries = sum(not record.get("conversation_id") for record in query_records)
        no_relevant_count = sum(
            record.get("retrieval_relevant") is False or "no_relevant_document" in unresolved_reasons(record)
            for record in query_records
        )
        low_retrieval_count = sum(
            record.get("retrieval_low_confidence") is True or "low_retrieval_confidence" in unresolved_reasons(record)
            for record in query_records
        )
        llm_fallback_count = sum(
            record.get("llm_grounded") is False or "llm_no_grounded_answer" in unresolved_reasons(record)
            for record in query_records
        )

        st.markdown("### A. Overall statistics")
        metric_cols = st.columns(3)
        metric_cols[0].metric("Total customer queries", len(query_records))
        metric_cols[1].metric("Total conversations (tracked)", len(known_conversations))
        metric_cols[2].metric("Human escalations", len(filtered_handoffs))
        metric_cols2 = st.columns(3)
        metric_cols2[0].metric("Most common intents", len(query_records) and Counter(r.get("intent", "unknown") for r in query_records).most_common(1)[0][0] or "—")
        metric_cols2[1].metric("Unresolved questions", len(unresolved_records))
        metric_cols2[2].metric("No relevant document retrieval", no_relevant_count)
        if legacy_queries:
            st.caption(f"{legacy_queries} older query record(s) have no conversation ID and are excluded from the tracked conversation count.")
        st.caption(f"LLM fallback / no grounded generation: {llm_fallback_count} · Low retrieval confidence: {low_retrieval_count} · Older logs lack explicit retrieval and groundedness fields. Records without parseable timestamps are excluded from date-filtered views.")

        intent_counts = Counter(str(record.get("intent", "unknown")) for record in query_records)
        intent_names = classifier.labels or sorted(set(intents_in_logs))
        intent_rows = [{"Intent": intent_name, "Queries": intent_counts.get(intent_name, 0)} for intent_name in intent_names]
        ranked_nonzero = [(name, count) for name, count in intent_counts.most_common() if count > 0]
        st.markdown("### B. Intent analytics")
        st.write("**Most frequently requested services**")
        st.dataframe([{"Intent": name, "Queries": count} for name, count in ranked_nonzero[:10]], use_container_width=True, hide_index=True)
        st.write("**Least frequently requested services**")
        st.dataframe(sorted(intent_rows, key=lambda row: (row["Queries"], row["Intent"]))[:10], use_container_width=True, hide_index=True)
        st.write("**Distribution across the 77 Banking77 intents**")
        intent_frame = pd.DataFrame(intent_rows)
        if not intent_frame.empty:
            st.bar_chart(intent_frame, x="Intent", y="Queries")
            st.dataframe(intent_frame, use_container_width=True, hide_index=True)

        st.markdown("### C. Unresolved-query analytics")
        reason_labels = {
            "no_relevant_document": "No relevant document found",
            "low_retrieval_confidence": "Retrieval confidence below 0.35",
            "llm_no_grounded_answer": "LLM fallback: no grounded generation",
            "low_intent_confidence": "Intent confidence below threshold",
            "human_escalation": "Escalated to a human agent",
            "unresolved_other": "Unresolved (other reason)",
        }
        reason_questions = {key: [] for key in reason_labels}
        unresolved_themes = Counter()
        for record, reasons in unresolved_records:
            safe_label = safe_analytics_question(str(record.get("question", "")))
            unresolved_themes[safe_label] += 1
            for reason in reasons:
                if reason in reason_questions:
                    reason_questions[reason].append(safe_label)
            if not reasons:
                reason_questions.setdefault("unresolved_other", []).append(safe_label)
        escalated_conversation_ids = {
            str(record.get("conversation_id"))
            for record, _ in filtered_handoffs
            if record.get("conversation_id")
        }
        for record in query_records:
            if record.get("conversation_id") and str(record["conversation_id"]) in escalated_conversation_ids:
                reason_questions["human_escalation"].append(safe_analytics_question(str(record.get("question", ""))))
        for record, _ in filtered_handoffs:
            if not record.get("conversation_id"):
                reason_questions["human_escalation"].append("[Earlier escalation; original query not linked]")
        unresolved_tables = []
        for reason, label in reason_labels.items():
            questions = Counter(reason_questions.get(reason, []))
            unresolved_tables.extend({"Reason": label, "Question theme": question, "Count": count} for question, count in questions.most_common())
        if unresolved_tables:
            st.dataframe(unresolved_tables, use_container_width=True, hide_index=True)
        else:
            st.info("No unresolved questions are recorded for this filter.")

        st.markdown("### D. Query and escalation charts")
        day_count = (end_day - start_day).days + 1
        day_axis = [start_day + timedelta(days=offset) for offset in range(max(1, day_count))]
        query_by_day = Counter(timestamp.date() for _, timestamp in filtered_queries)
        escalations_by_day = Counter(timestamp.date() for _, timestamp in filtered_handoffs)
        daily_frame = pd.DataFrame([{"Date": day.isoformat(), "Queries": query_by_day.get(day, 0)} for day in day_axis])
        escalation_frame = pd.DataFrame([{"Date": day.isoformat(), "Escalations": escalations_by_day.get(day, 0)} for day in day_axis])
        st.write("**Daily query volume**")
        st.line_chart(daily_frame, x="Date", y="Queries")
        st.write("**Resolved vs unresolved queries**")
        resolved_frame = pd.DataFrame([
            {"Status": "Resolved", "Queries": max(0, len(query_records) - len(unresolved_records))},
            {"Status": "Unresolved", "Queries": len(unresolved_records)},
        ])
        st.bar_chart(resolved_frame, x="Status", y="Queries")
        st.write("**Human escalations by day**")
        st.bar_chart(escalation_frame, x="Date", y="Escalations")
        st.write("**Most common unresolved question themes**")
        common_unresolved = [{"Question theme (privacy-scrubbed)": q, "Count": count} for q, count in unresolved_themes.most_common(10)]
        if common_unresolved:
            common_frame = pd.DataFrame(common_unresolved)
            st.bar_chart(common_frame, x="Question theme (privacy-scrubbed)", y="Count")
            st.dataframe(common_frame, use_container_width=True, hide_index=True)
        else:
            st.info("No unresolved question themes are recorded for this filter.")

        export_buffer = io.StringIO()
        writer = csv.writer(export_buffer)
        writer.writerow(["section", "label", "count"])
        writer.writerow(["summary", "customer_queries", len(query_records)])
        writer.writerow(["summary", "tracked_conversations", len(known_conversations)])
        writer.writerow(["summary", "unresolved_queries", len(unresolved_records)])
        writer.writerow(["summary", "human_escalations", len(filtered_handoffs)])
        writer.writerow(["summary", "no_relevant_document_retrieval", no_relevant_count])
        writer.writerow(["summary", "low_retrieval_confidence", low_retrieval_count])
        writer.writerow(["summary", "llm_no_grounded_generation", llm_fallback_count])
        for row in intent_rows:
            writer.writerow(["intent", row["Intent"], row["Queries"]])
        for day in day_axis:
            writer.writerow(["daily_queries", day.isoformat(), query_by_day.get(day, 0)])
            writer.writerow(["daily_escalations", day.isoformat(), escalations_by_day.get(day, 0)])
        for question_theme, count in unresolved_themes.most_common():
            writer.writerow(["unresolved_theme", question_theme, count])
        st.download_button(
            "Export filtered aggregate analytics as CSV",
            data=export_buffer.getvalue(),
            file_name="sbi_copilot_analytics.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if malformed_logs:
            st.caption(f"Skipped {malformed_logs} malformed log record(s).")

