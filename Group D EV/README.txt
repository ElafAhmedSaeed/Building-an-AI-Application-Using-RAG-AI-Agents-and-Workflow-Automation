WEEK 14 – FINAL LAB PROJECT | PLC TRAINING GUIDE ASSISTANT
Ali Diaa Noori | Al-Nahrain University | Automation and AI Engineering

1. Unzip this archive. Open https://colab.research.google.com/ and choose
   File > Upload notebook > Project_Notebook.ipynb.
2. In Colab, open Secrets (key icon on the left). Add GEMINI_API_KEY
   with a key from https://aistudio.google.com/apikey ; enable notebook access.
   Use a Free Tier project WITHOUT billing enabled. Never paste the key into
   a code cell. No paid subscription is required within the free quota.
3. Runtime > Run all. CPU is sufficient; first install/model download can
   take time. The original training TXT is embedded in the notebook, so no
   separate upload is needed. It is also provided in Source_Document/.
4. Section 7 calibrates the threshold on development questions, separate from
   the final questions. Section 10 makes a native tool demo. Section 11 runs
   nine fixed final questions once. Section 12 compares three chunk sizes.
5. Review each answer against its exact source. Edit MANUAL_REVIEW in its
   own settings cell, run that cell, then the saved-records grading cell.
   Do NOT rerun the evaluation to get a preferred answer. Correct/Partial/
   Incorrect/Unsupported/Correct refusal are answer labels. Tools: Pass/Fail.
   Review EXPERIMENT_REVIEW using the full retrieval details CSV as well.
6. Section 13 creates a temporary Gradio link; the login/password are printed
   in the notebook. Use the link yourself, not for public or confidential data.
   Ask in Arabic or English. The source table shows only cited evidence.
7. In the Colab Files panel, download results.csv, tool_log.csv, evaluation.csv,
   evaluation_records.json, retrieval_evaluation.csv, tool_evaluation.csv,
   evaluation_metrics.json, chunk_experiment.csv, chunk_experiment_details.csv,
   and chunk_experiment.png. Save the notebook with its actual outputs after
   removing the Gradio password/link output. Screenshot the extraction report,
   retrieval, a refusal, all three stages of at least two real tool calls,
   evaluation/chart, and working Gradio interface. Put them in Screenshots/.
8. Complete the report outline with actual outcomes. Do not submit the template
   as if the tests had already run. Close the Gradio demo (app.close()) when done.

CONFIGURATION
- Default: Gemini 3.1 Flash-Lite (gemini-3.1-flash-lite); change LLM_MODEL only if needed.
- Multilingual MiniLM; FAISS inner product on normalized vectors.
- 500 characters, 100 overlap, top_k=4, threshold initially 0.30 then calibrated.
- PDF and UTF-8 TXT supported; scanned PDFs require OCR (not implemented).
- For another document, upload it in the UI or change DOCUMENT_PATH before
  running. For graded evaluation, create new questions and calibration examples
  appropriate to the new source, prior to seeing any results.

FILES
Project_Notebook.ipynb: main submission, explanations after each code cell.
Source_Code.py: readable export; run the notebook rather than this export.
Source_Document/PLC_Training_Guide.txt: original fictional classroom guide.
Architecture_Diagram.png + .dot: diagram and editable Graphviz source.
Final_Project_Report.docx: report outline; actual results are pending.
Test_Questions_and_Results.csv: fixed questions and blank grading template.
Screenshots/: instructions for capturing actual evidence.

FREE TIER NOTES
- Check that the AI Studio project is marked Free Tier; do not activate billing.
- 429 means a quota or rate limit was reached. Review AI Studio limits; record
  failed test attempts rather than changing questions. No paid fallback.
- Only use nonconfidential documents; Google may use free-tier data to improve products.

VALIDATION STATUS
Notebook format and Python syntax checked. Offline checks exercised PDF/TXT
extraction, chunk sizes/metadata/reference phrases, safe calculator, conversion,
keyword count, threshold check and citation validation. Gemini adapter syntax checked; no live Gemini API,
embedding download/FAISS run or Gradio launch was performed here. Real tool
call evidence, scores, screenshots and final evaluation must come from Colab.
No fabricated results are included. RAG does not retrain or fine-tune a model.

References: course assignment (Prompt Engineering LAB, Week 14); Gemini API
native tool calling: https://ai.google.dev/gemini-api/docs/function-calling
Model IDs: https://ai.google.dev/gemini-api/docs/pricing
TXT is authored for this educational demonstration, not a manufacturer's guide.
