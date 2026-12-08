# Voltguard | 3-minute demo

1. **0:00 - Problem.** “Clouds and shading can both reduce PV output. Our
   prototype looks at electrical measurements and warns about patterns linked
   to labeled shading. It does not control the inverter.”
2. **0:30 - Run.** Open OPEN_DEMO.html, or launch the full local dashboard.
   Choose Normal demo. Point out actual AC power, the score, and zero alert
   episodes in this selected excerpt.
3. **1:00 - Show a fault.** Choose Shading demo. Point out the score threshold
   and explain that three consecutive readings above it are required.
   In the full dashboard, download a scored CSV if useful.
4. **1:45 - Explain evaluation.** “We trained before March, calibrated on March
   and tested on April-May. Whole labeled events stayed in one split. We
   detected 6 of 6 shading episodes and 77.72% of shading readings, with
   1.60% of normal readings incorrectly flagged.”
5. **2:25 - Be candid.** “This is one inverter and six positive test events.
   Accuracy alone is misleading: always Normal already scores 97.47%.
   We rejected the residual-only detector and longer alarm rules because
   they increased false alarms or worsened worst-case delays, respectively.”

**Likely question:** Why not merge the older laboratory dataset? Different
sensors, regimes and label definitions would make a pooled random split look
better without proving transfer. We retained the historical cross-mode
experiment separately and report its limitations.
