"""Render the exact five-file message complexity from the checked JSON (TeX Live)."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/"qwen-catalogue.json").read_bytes())
points=[]
for row in data:
    m=row["necessary_messages"]
    assert all(x["messages"]==m for x in row["sufficient_messages"].values())
    points.append((row["bits"],(m-1).bit_length(),m))

preamble=r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}\begin{tikzpicture}
\begin{axis}[width=3.35in,height=2.05in,
axis lines=left,axis line style={-},tick align=outside,
xmin=2.1,xmax=17.8,ymin=-.35,ymax=8.6,xtick={4,6,8,12,16},
ytick={0,1,3,5,7},ymajorgrids,grid style={black!12},
tick label style={font=\sffamily\scriptsize},
label style={font=\sffamily\small},
xlabel={Purchased bits per vocabulary code},ylabel={Extra bits per panel}]
"""
coordinates=" ".join(f"({x},{y})" for x,y,_ in points)
plot=r"\addplot+[ycomb,very thick,mark=*,mark size=2pt,color=blue!38!black] coordinates {"+coordinates+"};\n"
labels="\n".join(r"\node[above,font=\sffamily\scriptsize] at (axis cs:"+f"{x},{y}"+") {"+f"{m} msg"+"};" for x,y,m in points)
src=preamble+plot+labels+r"\end{axis}\end{tikzpicture}\end{document}"
with TemporaryDirectory() as tmp:
    work=Path(tmp)
    (work/"figure.tex").write_text(src,encoding="ascii")
    cmd=["pdflatex","-interaction=batchmode","-halt-on-error","figure.tex"]
    subprocess.run(cmd,cwd=work,check=True,stdout=subprocess.DEVNULL)
    (HERE/"complexity.pdf").write_bytes((work/"figure.pdf").read_bytes())
