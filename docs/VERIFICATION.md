# Release verification

- Rebuilt the bundled detector from the checksum-verified official CSV. The
  April-May frozen split exactly reproduced TN 311,791, FP 5,080, FN 1,831 and
  TP 6,388. The frozen cutoff is 0.8005749796586401.
- The Python test suite exercises causal feature boundaries, duplicate and
  invalid timestamps, missing signals, ignored labels, the checksum-verified
  bundled model, both demo scenarios, CLI scoring and dashboard CSV upload
  handling. The latter is exercised through the Streamlit app test runner.
- Offline replay interactions exercised in a JavaScript DOM test harness:
  case selection, counts, chart creation, cursor change, and alert state.
- Three report pages rendered and visually checked.
- This release was verified in a Linux Python 3.12 environment. The Windows
  launcher is provided but was not executed on a Windows computer. The
  HTML replay is standalone and does not require Python or a web server.
