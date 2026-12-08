"""Build the handoff PDF from fixed-split evidence. Needs ReportLab."""
from xml.sax.saxutils import escape
from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from voltguard.detector import ROOT

data = {x["split"]: x for x in json.loads((ROOT/"evidence/fixed_split_evaluation.json").read_text())}
fit = json.loads((ROOT/"evidence/training_fit.json").read_text())
path = ROOT/"docs/Voltguard_Final_Report.pdf"
ink=colors.HexColor("#142921"); muted=colors.HexColor("#3e5c50")
accent=colors.HexColor("#147852"); haze=colors.HexColor("#e9f5ef")
gray=colors.HexColor("#e1e9e4"); pale=colors.HexColor("#f4f7f5")
fonts=Path(os.environ.get("VOLTGUARD_REPORT_FONT_DIR","/usr/share/fonts/truetype/liberation"))
regular=fonts/"LiberationSans-Regular.ttf"
bold=fonts/"LiberationSans-Bold.ttf"
if not regular.is_file() or not bold.is_file():
    raise SystemExit("Set VOLTGUARD_REPORT_FONT_DIR to a directory with Liberation Sans Regular and Bold.")
pdfmetrics.registerFont(TTFont("ProjectSans",str(regular)))
pdfmetrics.registerFont(TTFont("ProjectSans-Bold",str(bold)))
pdfmetrics.registerFontFamily("ProjectSans",normal="ProjectSans",bold="ProjectSans-Bold")
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleX",fontName="ProjectSans-Bold",fontSize=34,leading=38,textColor=ink,spaceAfter=12))
styles.add(ParagraphStyle(name="LeadX",fontName="ProjectSans",fontSize=14,leading=20,textColor=muted,spaceAfter=15))
styles.add(ParagraphStyle(name="TagX",fontName="ProjectSans-Bold",fontSize=8,leading=11,textColor=accent,spaceAfter=8))
styles.add(ParagraphStyle(name="HeadX",fontName="ProjectSans-Bold",fontSize=15,leading=19,textColor=ink,spaceBefore=12,spaceAfter=6))
styles.add(ParagraphStyle(name="BodyX",fontName="ProjectSans",fontSize=10,leading=15,textColor=ink,spaceAfter=8))
styles.add(ParagraphStyle(name="NoteX",fontName="ProjectSans",fontSize=8.5,leading=13,textColor=muted,spaceAfter=8))
story=[]
def p(s,style="BodyX"): return Paragraph(s,styles[style])
def add(s,style="BodyX"): story.append(p(s,style))
def head(s): add(s,"HeadX")
def line(s): add(s,"NoteX")
def callout(text,w=491):
    t=Table([[p(text)]],colWidths=[w])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),haze),("BOX",(0,0),(-1,-1),.5,gray),
                           ("LEFTPADDING",(0,0),(-1,-1),12),("RIGHTPADDING",(0,0),(-1,-1),12),
                           ("TOPPADDING",(0,0),(-1,-1),9),("BOTTOMPADDING",(0,0),(-1,-1),3)]))
    story.extend([t,Spacer(1,7)])
def table(rows,widths):
    def style_cell(text,is_head=False):
        ps=ParagraphStyle(name="Cell",fontName="ProjectSans-Bold" if is_head else "ProjectSans",
           fontSize=8.6,leading=11.8,textColor=colors.white if is_head else ink,alignment=TA_LEFT)
        return Paragraph(escape(str(text)),ps)
    cells=[[style_cell(s, i==0) for s in row] for i,row in enumerate(rows)]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),ink),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,pale]),
        ("LINEBELOW",(0,-1),(-1,-1),.5,gray),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),7),
        ("BOTTOMPADDING",(0,0),(-1,-1),7)]))
    story.extend([t,Spacer(1,8)])
def page(label,title):
    add(label,"TagX"); add(title,"TitleX")
def pct(v): return f"{v:.2%}"

page("VOLTGUARD / PROJECT HANDOFF / DECEMBER 2026","Rooftop PV shading detection")
add("A local academic prototype for recognizing shading from solar inverter telemetry.","LeadX")
callout("<b>Delivered:</b> a frozen Random Forest, a local CSV-scoring dashboard, an offline replay, reproducible training, automated checks, and saved evaluation evidence.")
head("01  Problem and scope")
add("Lower power does not by itself prove a fault: weather and operating conditions also change output. Voltguard detects patterns associated with documented <b>Normal versus Shading</b> labels on one rooftop inverter. It warns only; it does not control the inverter or diagnose unrelated hardware faults.")
head("02  Inputs, model, and alarm")
table([["Stage","What it does"],
       ["Readings","Checks the timestamp and six electrical measurements: Ia, Ig, Pg, Va, Vg and Fg."],
       ["Features","Uses measured values and four changes from the preceding reading. Changes reset after a recording gap greater than 60 s."],
       ["Classifier","A 100-tree Random Forest scores shading. The imputer is fitted only on training rows. Fault codes are labels, never inputs."],
       ["Alarm","Only three consecutive scores strictly above 0.80057498 produce an alert. A gap over 60 s resets the streak."],
       ["Interface","Shows measured power, shading score, alarm starts, and a downloadable scored CSV. The offline replay uses selected real excerpts."]],[99,392])
head("03  Data handling")
add("The main experiment uses the public labeled Inverter 1 file (dt2). Unlabeled readings are excluded from label-based metrics. Whole shading events stay within a split. GPVS laboratory data are not merged into this model because the sensors, operating conditions, and fault definitions differ.")
line("Dataset reference: Graillet et al. (2022), <link href='https://doi.org/10.5281/zenodo.7157425' color='#147852'>Zenodo 7157425</link> (CC BY 4.0).")

story.append(PageBreak())
page("VOLTGUARD / MODEL EVIDENCE","What the model achieved")
add("Chronological evaluation on one rooftop PV installation.","LeadX")
table([["Partition","Date range (local)","Normal readings","Shading readings","Events"],
 ["Train","Oct 2021 to Feb 2022",f'{data["Train"]["normal_rows"]:,}',f'{data["Train"]["shading_rows"]:,}',data["Train"]["events_total"]],
 ["Validation","March 2022",f'{data["Validation"]["normal_rows"]:,}',f'{data["Validation"]["shading_rows"]:,}',data["Validation"]["events_total"]],
 ["Test","April to May 2022",f'{data["Test"]["normal_rows"]:,}',f'{data["Test"]["shading_rows"]:,}',data["Test"]["events_total"]],
 ["Later normal check","June to Oct 6, 2022",f'{data["Later"]["normal_rows"]:,}',"0","0"]],[100,119,93,93,86])
test=data["Test"]; later=data["Later"]
head("Headline results")
table([["Metric","Value","What it means"],
 ["Training accuracy",pct(fit["default_prediction_training_accuracy"]),"Default classifier on 149,214 fitted rows. The 75% training requirement was met."],
 ["April-May accuracy",pct(test["accuracy"]),"Frozen alert rule. Always Normal scored 97.47% and detected zero shading readings."],
 ["Shading recall / precision",f'{pct(test["fault_recall"])} / {pct(test["precision"])}',"6,388 of 8,219 shading readings flagged; 55.70% of flagged labeled readings were shading."],
 ["Shading events / median delay","6 / 6; 26 s","An event is hit if an alarm overlaps a labeled event. An already active alarm can give zero delay."],
 ["Normal readings flagged",pct(test["normal_row_false_alarm_rate"]),"5,080 among 316,871 April-May normal readings; 7.43 episodes per observed day."],
 ["Later normal readings flagged",pct(later["normal_row_false_alarm_rate"]),"2,209 among 685,438 labeled normal readings. No positive labels in this check."]],[156,100,235])
callout("<b>Interpretation:</b> Report shading recall and false-alarm burden beside accuracy. Six positive test events are promising for a prototype, not enough to establish reliable performance at a new site.")

story.append(PageBreak())
page("VOLTGUARD / EXPERIMENT LOG AND DEMO","Decisions and limitations")
add("What was kept, what was rejected, and how to demonstrate the project.","LeadX")
head("Weather-adjusted expected power")
add("On the same 323,933 matched April-May readings, the weather-only expected-power residual increased shading recall from 77.75% to 88.52%, but increased normal-reading flags from 1.60% to 9.27%. Both methods hit all six events. Keep the electrical Random Forest as the alert detector.")
head("Alarm persistence")
add("On March validation only, waiting for 3, 5 and 10 consecutive readings gave 11.77, 5.73 and 2.23 false episodes per observed day, respectively. All three hit 11 events, but one fault was delayed by 50 minutes or more under the longer rules. The 3-reading rule was retained. Rapid irradiance drops were associated with about twice the false episode start rate per comparable exposure; the analysis does not establish causation.")
head("Historical GPVS lab track")
add("The separate V2 run produced 19.55% test accuracy from IPPT to MPPT and 19.78% in the reverse direction. These are historical scenario-classification results, not outputs of this packaged binary model. The original laboratory dataset is documented at <link href='https://doi.org/10.17632/n76t439f65.1' color='#147852'>Mendeley Data 10.17632/n76t439f65.1</link>.")
head("How to demonstrate it")
add("Open <b>OPEN_DEMO.html</b> and switch between Normal and Shading. Move the cursor to a flagged reading and explain the three-reading rule. To score new data, run the local dashboard using <b>Run_Voltguard.bat</b> and choose Upload CSV. The dashboard and CLI use the same bundled model.")
head("Limitations and next validation")
add("The pilot is one inverter with few labeled positive events. The April-May period has been inspected during development, and the later interval contains only labeled Normal readings. Before operational use, freeze the detector and evaluate on independently labeled positives and normals from other runs or installations. Keep this prototype separate from inverter control or protective equipment.")

def footer(canvas,doc):
    canvas.saveState()
    w,h=A4
    canvas.setStrokeColor(gray);canvas.line(52,43,w-52,43)
    canvas.setFillColor(muted);canvas.setFont("ProjectSans",8)
    canvas.drawString(52,28,"VOLTGUARD  /  Academic prototype")
    canvas.drawRightString(w-52,28,f"{doc.page:02d} / 03")
    canvas.restoreState()
doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=52,leftMargin=52,topMargin=42,bottomMargin=56,
                      title="Voltguard | Final Project Report",author="Voltguard project team",allowSplitting=1)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
