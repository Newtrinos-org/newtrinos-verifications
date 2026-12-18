import re, sys
src = sys.argv[1]; tf = ".52968 0 0 -.52968 117.512 175.5"
txt = open(src).read()
paths = []
for m in re.finditer(r'<stroke_path ([^>]*)>(.*?)</stroke_path>', txt, re.S):
    if f'transform="{tf}"' not in m.group(1): continue
    paths.append([(float(a), float(b)) for a, b in re.findall(r'<(?:moveto|lineto) x="([-\d.]+)" y="([-\d.]+)"', m.group(2))])
y2c = lambda y: 495 + (y - 37.756) * 5 / ((201.857 - 37.756) / 4)
xio = lambda x: -2.70 + (x - 62.033) * 0.05 / ((340.867 - 62.033) / 7)
xno = lambda x: 2.35 + (x - 420.933) * 0.05 / ((699.767 - 420.933) / 7)
sel = {105: ('IO', 'dyb_pull', xio), 106: ('IO', 'lbl_pull', xio), 107: ('IO', 'juno_dyb', xio), 109: ('IO', 'juno_dyb_lbl', xio),
       221: ('NO', 'dyb_pull', xno), 222: ('NO', 'lbl_pull', xno), 223: ('NO', 'juno_dyb', xno), 225: ('NO', 'juno_dyb_lbl', xno)}
print("""# JUNO, arXiv:2609.37895v1, Fig. 7 (page 10): chi^2 versus Delta m^2_31 for IO and NO, extracted from the vector
# graphics in the PDF (stroked paths, exact vertices; straight lines in between).
# Axis calibration from the major tick marks: x -2.70..-2.35 (IO) and 2.35..2.70 (NO) in steps of 0.05 x 1e-3 eV^2,
# y 495..515 in steps of 5 (chi^2). Points at chi^2 = 515.0 (top edge) are clipped by the axes.
# Curves:
#  dyb_pull       Daya Bay Delta m^2_31 pull term (red dashed), drawn offset onto the chi^2 axis
#  lbl_pull       NuFIT LBL Delta m^2_31 pull term (black dashed), drawn offset onto the chi^2 axis
#  juno_dyb       JUNO (+TAO, DYB near detectors) chi^2 with the Daya Bay pull (red solid)
#  juno_dyb_lbl   the same with the Daya Bay and LBL pulls (black solid)
# Quoted in the figure: Delta chi^2(IO-NO) = 0.05 (DYB) and 4.86 (DYB+LBL).
#
#ordering curve dm2_31_1e-3eV2 chi2""")
for i, (o, c, fx) in sel.items():
    for x, y in paths[i]:
        print(f"{o} {c} {fx(x):.5f} {y2c(y):.4f}")
